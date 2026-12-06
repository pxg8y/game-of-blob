"""Dual Conservation Audit (1st-Law Energy + 7-Pool Zero-Loss Minerals) for Open-Ended RL & ALife.

Verifies that across N ticks of active P1-P8 dynamics:
- |E_drift_exact| < eff_e_tol (canonical E_blob across soil, flora, seeds, gut-seeds, blobs, pathogens, rocks/nests)
- |M_drift|       < eff_m_tol (canonical M_std across all 7 closed mineral reservoirs)
- Third Law non-negativity across all energy and mineral pools (including seed bank, gut seeds, pathogens, obstacles).

Usage:
    python scripts/energy_audit.py 600
    python scripts/energy_audit.py 3000 --width 48 --rec 16 --seed 42
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.world import SimulationWorld


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict Dual Conservation (E + M) audit.")
    ap.add_argument("ticks", nargs="?", type=int, default=1500, help="Number of dt=1 ticks to simulate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blobs", type=int, default=350)
    ap.add_argument("--width", type=int, default=48, help="Hidden layer width (v5 default: 48)")
    ap.add_argument("--depth", type=int, default=2, help="Hidden layer depth (v5 default: 2)")
    ap.add_argument("--rec", type=int, default=16, help="Recurrent working-memory dimension (v5 default: 16)")
    ap.add_argument("--tol", type=float, default=1e-9, help="Base absolute tolerance for E & M drift")
    ap.add_argument("--legacy-scaffolding", action="store_true", help="Audit legacy v4 scaffolding mode")
    a = ap.parse_args()

    cfg = WorldConfig(
        initial_blobs=int(a.blobs),
        legacy_guild_scaffolding=bool(a.legacy_scaffolding),
        conservation_tolerance=float(a.tol),
    )
    net = NetworkConfig(depth=int(a.depth), width=int(a.width), recurrent_dim=int(a.rec))
    w = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=int(a.seed))

    max_abs_e_drift = 0.0
    max_abs_m_drift = 0.0
    eff_e_tol = float(a.tol)
    eff_m_tol = float(a.tol)
    t0 = time.perf_counter()

    try:
        for t in range(int(a.ticks)):
            n0 = w.blob_soa.count
            e0 = float(np.sum(w.blob_soa.energy[:n0], dtype=np.float64)) if n0 > 0 else 0.0
            w.step(1)
            n1 = w.blob_soa.count
            e1 = float(np.sum(w.blob_soa.energy[:n1], dtype=np.float64)) if n1 > 0 else 0.0
            f1 = (
                float(
                    np.sum(w.blob_soa.food_today[:n1], dtype=np.float64)
                    + np.sum(w.blob_soa.surplus_food[:n1], dtype=np.float64)
                )
                if n1 > 0
                else 0.0
            )

            check_now = (t < 5) or ((t + 1) % 100 == 0) or (t == int(a.ticks) - 1)
            if check_now:
                el = w.get_energy_ledger(round_display=False)
                ml = w.get_mineral_ledger()
                ed = float(el["drift_error_exact"])
                md = float(ml["mineral_drift"])
                max_abs_e_drift = max(max_abs_e_drift, abs(ed))
                max_abs_m_drift = max(max_abs_m_drift, abs(md))
                print(
                    f"t={t + 1:5d} day={w.day_number:3d} n={n1:4d} dN={n1 - n0:+4d} "
                    f"E_bio={e1:7.1f} dE={e1 - e0:+6.1f} stom={f1:5.1f} foods={w.food_soa.count:4d} "
                    f"seeds={w.seed_bank.count:3d} gut={w.gut_seeds.count:2d} "
                    f"E_drift={ed:+.3e} M_drift={md:+.3e}",
                    flush=True,
                )
                eff_e_tol = max(float(a.tol), 1e-12 * max(1.0, abs(float(el["expected_energy"]))))
                eff_m_tol = max(float(a.tol), 1e-12 * max(1.0, abs(float(ml["initial_mineral"]))))
                if abs(ed) >= eff_e_tol:
                    raise AssertionError(
                        f"1st-Law Energy conservation violated at tick {t + 1}: E_drift={ed:.6e} (tol={eff_e_tol:.3e})"
                    )
                if abs(md) >= eff_m_tol:
                    raise AssertionError(
                        f"Zero-Loss Mineral conservation violated at tick {t + 1}: M_drift={md:.6e} (tol={eff_m_tol:.3e})"
                    )

        elapsed = max(1e-6, time.perf_counter() - t0)
        el = w.get_energy_ledger(round_display=False)
        ml = w.get_mineral_ledger()
        eff_e_tol = max(float(a.tol), 1e-12 * max(1.0, abs(float(el["expected_energy"]))))
        eff_m_tol = max(float(a.tol), 1e-12 * max(1.0, abs(float(ml["initial_mineral"]))))

        # Third-Law non-negativity audit across ALL reservoirs (soil, blobs, foods, seeds, gut, pathogens, rocks)
        if w.soil is None:
            raise AssertionError("SoilGrid must be initialized")
        for label, arr in (
            ("soil.nutrients", w.soil.nutrients),
            ("soil.humus", w.soil.humus),
            ("soil.detritus", w.soil.detritus),
            ("soil.chem_toxin_energy", w.soil.chem_toxin_energy),
            ("soil.mineral_inorg", w.soil.mineral_inorg),
            ("soil.mineral_org", w.soil.mineral_org),
        ):
            mn = float(np.min(arr))
            if mn < 0.0:
                raise AssertionError(f"Negative reservoir in {label}: min={mn:.6e}")

        if w.blob_soa.count > 0:
            nb = w.blob_soa.count
            for label, arr in (
                ("blob.energy", w.blob_soa.energy[:nb]),
                ("blob.surplus_energy", w.blob_soa.surplus_energy[:nb]),
                ("blob.food_today", w.blob_soa.food_today[:nb]),
                ("blob.surplus_food", w.blob_soa.surplus_food[:nb]),
                ("blob.mineral", w.blob_soa.mineral[:nb]),
                ("blob.stomach_mineral", w.blob_soa.stomach_mineral[:nb]),
                ("blob.surplus_mineral", w.blob_soa.surplus_mineral[:nb]),
                ("blob.infection_energy", w.blob_soa.infection_energy[:nb]),
                ("blob.infection_mineral", w.blob_soa.infection_mineral[:nb]),
            ):
                mn = float(np.min(arr))
                if mn < 0.0:
                    raise AssertionError(f"Negative reservoir in {label}: min={mn:.6e}")

        if w.food_soa.count > 0:
            nf = w.food_soa.count
            if float(np.min(w.food_soa.energy[:nf])) < 0.0:
                raise AssertionError("Negative food_soa.energy")
            if float(np.min(w.food_soa.mineral[:nf])) < 0.0:
                raise AssertionError("Negative food_soa.mineral")

        if w.seed_bank.count > 0:
            ns = w.seed_bank.count
            if float(np.min(w.seed_bank.energy[:ns])) < 0.0:
                raise AssertionError("Negative seed_bank.energy")
            if float(np.min(w.seed_bank.mineral[:ns])) < 0.0:
                raise AssertionError("Negative seed_bank.mineral")

        if w.gut_seeds.count > 0:
            ng = w.gut_seeds.count
            if float(np.min(w.gut_seeds.energy[:ng])) < 0.0:
                raise AssertionError("Negative gut_seeds.energy")
            if float(np.min(w.gut_seeds.mineral[:ng])) < 0.0:
                raise AssertionError("Negative gut_seeds.mineral")

        for ob in w.obstacles:
            if float(getattr(ob, "stored_energy", 0.0)) < 0.0:
                raise AssertionError(f"Negative obstacle.stored_energy on obstacle #{ob.id}")
            if float(getattr(ob, "mineral_store", 0.0)) < 0.0:
                raise AssertionError(f"Negative obstacle.mineral_store on obstacle #{ob.id}")

        print("-" * 96)
        print(
            f"AUDIT PASS ({a.ticks} ticks in {elapsed:.2f}s = {a.ticks / elapsed:.1f} ticks/s)\n"
            f"  Energy : sys={el['system_energy']:.4f} exp={el['expected_energy']:.4f} "
            f"drift={el['drift_error_exact']:+.3e} (max_abs={max_abs_e_drift:.3e} < eff_tol={eff_e_tol:.3e})\n"
            f"           soil={el['soil_energy']:.2f} (tox={el['soil_chem_toxin_energy']:.2f}) "
            f"foods={el['fruits_energy']:.2f} seeds={el['seed_bank_energy']:.2f} "
            f"blobs={el['biomass_energy']:.2f} path={el['pathogens_energy']:.2f} "
            f"rocks={el['natural_rocks_energy']:.2f} nests={el['built_nests_energy']:.2f}\n"
            f"  Mineral: sys={ml['system_mineral']:.6f} init={ml['initial_mineral']:.6f} "
            f"drift={ml['mineral_drift']:+.3e} (max_abs={max_abs_m_drift:.3e} < eff_tol={eff_m_tol:.3e})\n"
            f"           inorg={ml['soil_inorg_M']:.3f} org={ml['soil_org_M']:.3f} "
            f"rocks={ml['rocks_M']:.3f} foods={ml['foods_M']:.3f} seeds={ml['seeds_M']:.3f} "
            f"blobs={ml['blobs_M']:.3f} path={ml['pathogens_M']:.4f}",
            flush=True,
        )
    finally:
        w.close()


if __name__ == "__main__":
    main()
