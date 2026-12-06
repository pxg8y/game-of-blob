"""Century-scale long-run soak harness with single-source OEE v2, ablations, Schema v5 checkpoints & resume.

Uses `world.oee` as the single authoritative `OEEMonitor` (eliminating duplicate OEE computation),
supports multi-decade/century runs via `--days` or `--years` + `--days-per-year`, configurable
neural topology (`--width`, `--depth`, `--rec`), per-pillar `--ablation`, and clean atomic
Schema v5 checkpoint/resume.

Examples:
    python scripts/soak_open_ended.py --days 400 --width 48 --rec 16 --out runs/oe1 --seed 1
    python scripts/soak_open_ended.py --years 5 --days-per-year 120 --out runs/century --seed 42
    python scripts/soak_open_ended.py --days 800 --out runs/oe1 --resume
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, TextIO, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blob_sim.checkpoint import load_checkpoint, rotate_checkpoints, save_checkpoint
from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.logger import (
    CENTURY_CSV_COLUMNS,
    VERIFICATION_CSV_COLUMNS,
    snapshot_to_century_row,
    snapshot_to_verification_row,
)
from blob_sim.world import SimulationWorld

ABLATION_MODES = (
    "none",
    "no-stoich",
    "no-climate",
    "no-flora",
    "no-pathogens",
    "no-multicell",
    "no-social",
    "no-complex",
    "legacy",
)

_CKPT_DAY_RE = re.compile(r"ckpt_day(\d+)\.pkl$", re.IGNORECASE)
_WORLD_FIELDS = {f.name for f in dataclasses.fields(WorldConfig)}
_NET_FIELDS = {f.name for f in dataclasses.fields(NetworkConfig)}


def _ckpt_day_sort_key(p: Path) -> Tuple[int, float, str]:
    m = _CKPT_DAY_RE.search(p.name)
    day_num = int(m.group(1)) if m else -1
    try:
        mt = p.stat().st_mtime
    except OSError:
        mt = 0.0
    return (day_num, mt, p.name)


def _parse_override_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        low = raw.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("none", "null"):
            return None
        return raw


def _apply_ablation(ablation: str, w_over: Dict[str, Any], n_over: Dict[str, Any]) -> None:
    if ablation == "no-stoich":
        w_over["stoichiometry_enabled"] = False
    elif ablation == "no-climate":
        w_over["climate_epochs_enabled"] = False
    elif ablation == "no-flora":
        w_over["flora_coevolution_enabled"] = False
    elif ablation == "no-pathogens":
        w_over["pathogens_enabled"] = False
    elif ablation == "no-multicell":
        w_over["multicellular_enabled"] = False
    elif ablation == "no-social":
        w_over["social_learning_enabled"] = False
    elif ablation == "no-complex":
        n_over["complexification"] = False
    elif ablation == "legacy":
        w_over["legacy_guild_scaffolding"] = True


def _prepare_csv(
    csv_path: Path, columns: List[str], is_resuming: bool, resume_day: int
) -> Tuple[TextIO, Any, Set[int]]:
    """Open CSV telemetry file for writing or clean `--resume` appending."""
    if not is_resuming or not csv_path.exists() or csv_path.stat().st_size == 0:
        fh = csv_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(fh)
        writer.writerow(columns)
        fh.flush()
        return fh, writer, set()

    kept_rows: List[List[str]] = []
    seen_days: Set[int] = set()
    needs_rewrite = False
    expected_cols = len(columns)

    raw_bytes = csv_path.read_bytes()
    if raw_bytes and not raw_bytes.endswith(b"\n"):
        needs_rewrite = True
    rows = list(csv.reader(raw_bytes.decode("utf-8", errors="replace").splitlines()))
    if not rows:
        needs_rewrite = True
    else:
        header = rows[0]
        if header != columns:
            needs_rewrite = True
        if "day" in header:
            day_idx = header.index("day")
            for row in rows[1:]:
                if not row or len(row) != expected_cols:
                    needs_rewrite = True
                    continue
                try:
                    row_day = int(float(row[day_idx]))
                except ValueError:
                    needs_rewrite = True
                    continue
                if row_day >= resume_day or row_day in seen_days:
                    needs_rewrite = True
                    continue
                seen_days.add(row_day)
                kept_rows.append(row)
        else:
            needs_rewrite = True

    if needs_rewrite:
        tmp = csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as tmp_fh:
            tmp_writer = csv.writer(tmp_fh)
            tmp_writer.writerow(columns)
            tmp_writer.writerows(kept_rows)
            tmp_fh.flush()
        os.replace(tmp, csv_path)

    fh = csv_path.open("a", newline="", encoding="utf-8")
    return fh, csv.writer(fh), seen_days


def _prepare_oee_jsonl(oee_path: Path, is_resuming: bool, resume_day: int) -> Set[int]:
    """Reset oee.jsonl on fresh runs, or trim corrupt/future lines (>= resume_day) on `--resume`."""
    if not is_resuming:
        if oee_path.exists():
            oee_path.write_bytes(b"")
        return set()
    if not oee_path.exists() or oee_path.stat().st_size == 0:
        return set()

    raw_bytes = oee_path.read_bytes()
    needs_rewrite = not raw_bytes.endswith(b"\n")
    kept_lines: List[bytes] = []
    seen_days: Set[int] = set()
    for raw_line in raw_bytes.splitlines():
        if not raw_line.strip():
            needs_rewrite = True
            continue
        try:
            rec = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            needs_rewrite = True
            continue
        if not isinstance(rec, dict) or "day" not in rec:
            needs_rewrite = True
            continue
        try:
            rec_day = int(rec["day"])
        except (TypeError, ValueError):
            needs_rewrite = True
            continue
        # Checkpoint at resume_day was saved at the start of resume_day (days < resume_day completed)
        if rec_day >= resume_day or rec_day in seen_days:
            needs_rewrite = True
            continue
        seen_days.add(rec_day)
        kept_lines.append(raw_line)

    if needs_rewrite:
        tmp = oee_path.with_suffix(".jsonl.tmp")
        with tmp.open("wb") as tmp_fh:
            if kept_lines:
                tmp_fh.write(b"\n".join(kept_lines) + b"\n")
            tmp_fh.flush()
        os.replace(tmp, oee_path)
    return seen_days


def _find_oee_record_for_day(monitor: Any, target_day: int) -> Optional[Dict[str, Any]]:
    hist = getattr(monitor, "history", None) or []
    for rec in reversed(hist):
        if int(rec.get("day", -1)) == int(target_day):
            return rec
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Century-scale soak harness for pure Open-Ended RL & ALife.")
    ap.add_argument("--days", type=int, default=0, help="Run until this simulated day completes (days 1..N)")
    ap.add_argument("--years", type=float, default=0.0, help="Run for N planetary years (years * days-per-year)")
    ap.add_argument("--days-per-year", type=int, default=120, help="Simulated days per orbital year (60/120/365)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/soak")
    ap.add_argument("--ckpt-every", type=int, default=50, help="Days between Schema v5 checkpoints (0=only at end)")
    ap.add_argument("--resume", action="store_true", help="Resume from newest checkpoint in --out")
    ap.add_argument("--initial-blobs", type=int, default=0)
    ap.add_argument("--depth", type=int, default=2, help="Hidden layer count")
    ap.add_argument("--width", type=int, default=48, help="Initial supernet hidden width")
    ap.add_argument("--rec", type=int, default=16, help="Recurrent working-memory dimension")
    ap.add_argument("--ablation", choices=ABLATION_MODES, default="none", help="Per-pillar ablation switch")
    ap.add_argument("--century-csv", action="store_true", help="Also write full 80-column century_telemetry.csv")
    ap.add_argument("--strict-conservation", action="store_true", help="Assert |E_drift|<1e-9 & |M_drift|<1e-9 daily")
    ap.add_argument("--override", nargs="*", default=[], help="WorldConfig or NetworkConfig overrides key=value")
    a = ap.parse_args()

    target_days = int(a.days)
    if target_days <= 0:
        if float(a.years) > 0.0:
            target_days = max(1, int(round(float(a.years) * max(1, int(a.days_per_year)))))
        else:
            target_days = 100

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(out.glob("ckpt_day*.pkl"), key=_ckpt_day_sort_key)
    is_resuming = bool(a.resume and ckpts)
    if is_resuming:
        world, loaded_mon, _ = load_checkpoint(ckpts[-1])
        # Single source of truth: world.oee
        if world.oee is None and loaded_mon is not None:
            world.oee = loaded_mon
        monitor = world.oee
        print(f"resumed from {ckpts[-1].name} at day {world.day_number}", flush=True)
    else:
        w_over: Dict[str, Any] = {"days_per_year": int(a.days_per_year)}
        n_over: Dict[str, Any] = {"depth": int(a.depth), "width": int(a.width), "recurrent_dim": int(a.rec)}
        _apply_ablation(a.ablation, w_over, n_over)
        for kv in a.override:
            if "=" not in kv:
                raise SystemExit(f"Invalid --override {kv!r}: expected key=value")
            k, v = kv.split("=", 1)
            k = k.strip()
            parsed_v = _parse_override_value(v)
            if k in _WORLD_FIELDS:
                w_over[k] = parsed_v
            elif k in _NET_FIELDS:
                n_over[k] = parsed_v
            else:
                raise SystemExit(f"Unknown config override key: {k!r}")
        if a.initial_blobs:
            w_over["initial_blobs"] = int(a.initial_blobs)
        cfg = WorldConfig(**w_over)
        net_cfg = NetworkConfig(**n_over)
        world = SimulationWorld(world_cfg=cfg, net_cfg=net_cfg, seed=int(a.seed))
        monitor = world.oee

    if monitor is None:
        raise RuntimeError("SimulationWorld.oee monitor is not initialized")

    oee_path = out / "oee.jsonl"
    csv_path = out / "verification_telemetry.csv"
    written_oee_days = _prepare_oee_jsonl(oee_path, is_resuming=is_resuming, resume_day=int(world.day_number))
    csv_fh, csv_writer, written_csv_days = _prepare_csv(
        csv_path, VERIFICATION_CSV_COLUMNS, is_resuming=is_resuming, resume_day=int(world.day_number)
    )
    ccsv_fh = None
    ccsv_writer = None
    written_ccsv_days: Set[int] = set()
    if a.century_csv:
        ccsv_path = out / "century_telemetry.csv"
        ccsv_fh, ccsv_writer, written_ccsv_days = _prepare_csv(
            ccsv_path, CENTURY_CSV_COLUMNS, is_resuming=is_resuming, resume_day=int(world.day_number)
        )

    last_day = world.day_number
    last_ckpt_day = last_day if is_resuming else -1
    t0 = time.time()
    ticks_run = 0
    try:
        while world.day_number <= target_days:
            world.step(1)
            ticks_run += 1
            if world.day_number != last_day:
                prev_day = last_day
                last_day = world.day_number
                snap = world.telemetry.daily_logs[-1] if world.telemetry.daily_logs else None
                completed_day = int(snap.get("day", prev_day)) if snap is not None else prev_day
                oee_rec = _find_oee_record_for_day(monitor, completed_day) or {}

                if snap is not None and completed_day not in written_csv_days:
                    csv_writer.writerow(snapshot_to_verification_row(snap, oee_rec=oee_rec))
                    csv_fh.flush()
                    written_csv_days.add(completed_day)
                if (
                    ccsv_writer is not None
                    and ccsv_fh is not None
                    and snap is not None
                    and completed_day not in written_ccsv_days
                ):
                    ccsv_writer.writerow(snapshot_to_century_row(snap, oee_rec=oee_rec))
                    ccsv_fh.flush()
                    written_ccsv_days.add(completed_day)

                if a.strict_conservation:
                    el = world.get_energy_ledger(round_display=False)
                    ml = world.get_mineral_ledger()
                    eff_e_tol = max(1e-9, 1e-12 * max(1.0, abs(float(el["expected_energy"]))))
                    eff_m_tol = max(1e-9, 1e-12 * max(1.0, abs(float(ml["initial_mineral"]))))
                    if abs(float(el["drift_error_exact"])) >= eff_e_tol or abs(float(ml["mineral_drift"])) >= eff_m_tol:
                        raise AssertionError(
                            f"Conservation drift at day {completed_day}: "
                            f"E={el['drift_error_exact']:.3e} (tol={eff_e_tol:.2e}), "
                            f"M={ml['mineral_drift']:.3e} (tol={eff_m_tol:.2e})"
                        )

                if oee_rec and completed_day not in written_oee_days:
                    oee_out = dict(oee_rec)
                    oee_out["extinctions"] = len(getattr(world, "extinction_events", []))
                    oee_out["climate"] = round(world.climate_multiplier, 3)
                    oee_out["max_gen"] = max((b.generation for b in world.blobs if b.alive), default=0)
                    with oee_path.open("ab") as ofh:
                        ofh.write((json.dumps(oee_out) + "\n").encode("utf-8"))
                    written_oee_days.add(completed_day)

                if completed_day % 5 == 0 or completed_day == target_days:
                    elapsed = max(1e-6, time.time() - t0)
                    el = world.get_energy_ledger(round_display=False)
                    ml = world.get_mineral_ledger()
                    print(
                        json.dumps(
                            {
                                "day": completed_day,
                                "pop": world.blob_soa.count,
                                "tps": round(ticks_run / elapsed, 1),
                                "E_drift": float(f"{el['drift_error_exact']:.2e}"),
                                "M_drift": float(f"{ml['mineral_drift']:.2e}"),
                                "bedau_class": oee_rec.get("bedau_class", 1),
                                "Q": oee_rec.get("spectral_modularity_q", 0.0),
                                "H_max": oee_rec.get("max_active_neurons", 0),
                                "MTI": oee_rec.get("mti", 0.0),
                                "epoch": world.get_climate_summary().get("epoch_id", ""),
                            }
                        ),
                        f"{elapsed:.1f}s",
                        flush=True,
                    )

                if a.ckpt_every > 0 and completed_day % a.ckpt_every == 0:
                    save_checkpoint(world, out / f"ckpt_day{world.day_number:06d}.pkl", monitor=monitor)
                    rotate_checkpoints(out, keep=3)
                    last_ckpt_day = world.day_number

        if world.day_number != last_ckpt_day:
            save_checkpoint(world, out / f"ckpt_day{world.day_number:06d}.pkl", monitor=monitor)
            rotate_checkpoints(out, keep=3)
        print("summary", json.dumps(monitor.summary()), flush=True)
    finally:
        csv_fh.close()
        if ccsv_fh is not None:
            ccsv_fh.close()
        world.close()


if __name__ == "__main__":
    main()
