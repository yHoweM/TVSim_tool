#!/usr/bin/env python3
"""Multi-fold GEMM study: TVSim K-fold accounting vs SCALE-Sim v2.0.2.

Motivation.  The preregistered OS/WS agreement grids (``scalesim_differential*.json``)
use small K, so the OS lowering always runs a single K fold (tile_k = K).  This
runner stresses the K dimension (K up to 8960) with the TVSim fold depth set to
the array size, i.e. TVSim re-charges the fill/drain skew of paper Eq. (1),
(E-1) + K_k + (F-1), on every one of K_f = ceil(K/K_t) folds.

Expected divergence (OS).  SCALE-Sim OS folds only M/N (systolic_compute_os.py:
row_fold = ceil(M/arr_row), col_fold = ceil(N/arr_col)); K streams continuously
(T = K), so it pays the skew once per output tile.  TVSim with tile_k = array
pays it once per fold per output tile.  The predicted gap is therefore

    delta_pred = tiles_m * tiles_n * (E + F - 2) * (K_f - 1)

per layer (E = F = array here), plus the known +1/cycle single-fold baseline
offset measured in the single-fold evidence.

Expected agreement (WS).  SCALE-Sim WS folds the weight matrix physically
(systolic_compute_ws.py: row_fold = ceil(K/arr_row)), which corresponds 1:1 to
TVSim's K x N tiles.  Both sides re-charge per-fold skew, so the multifold grid
should stay aligned; the residual follows the empirical bookkeeping law
tvsim_core - scalesim = -(num_tiles - 1) measured on the preregistered WS grid.

SRAM is raised to 4096 kB per operand so the largest matrices (160 x 8960 ifmap,
8960 x 128 filter, 1 byte/element) fit and InterfaceBandwidth = CALC keeps every
case compute-bound, same as the preregistered runners.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from model_validation.runners.tvsim1_wan.scalesim_adapter import run_scalesim_direct
from tvsim_core.lowering.gemm import (
    lower_output_stationary_gemm,
    lower_weight_stationary_gemm,
)


MS = (64, 160)
NS = (64, 128)
KS = (256, 512, 1024, 4096, 8960)
ARRAY_SIZES = (16, 32, 64, 128)
SRAM_KB = 4096


def stats(subset: list[dict]) -> dict:
    apes = sorted(r["ape_percent"] for r in subset)
    return {
        "n": len(subset),
        "mape_percent": sum(apes) / len(apes),
        "p90_ape_percent": apes[math.ceil(0.9 * len(apes)) - 1],
        "max_ape_percent": apes[-1],
    }


def residual_stats(subset: list[dict]) -> dict:
    residuals = [r["delta_measured"] - r["delta_predicted"] for r in subset]
    return {
        "n": len(subset),
        "mean_residual_cycles": sum(residuals) / len(residuals),
        "min_residual_cycles": min(residuals),
        "max_residual_cycles": max(residuals),
        "max_abs_residual_cycles": max(abs(r) for r in residuals),
    }


def run_os() -> list[dict]:
    rows = []
    for array in ARRAY_SIZES:
        for m in MS:
            for n in NS:
                for k in KS:
                    folds = math.ceil(k / array)
                    tiles_m = math.ceil(m / array)
                    tiles_n = math.ceil(n / array)
                    multifold = lower_output_stationary_gemm(
                        f"a{array}_m{m}n{n}k{k}", m, n, k, array, array, array
                    )
                    singlefold = lower_output_stationary_gemm(
                        f"a{array}_m{m}n{n}k{k}_sf", m, n, k, array, array, k
                    )
                    tvsim_cycles = sum(t.total_cycles for t in multifold)
                    tvsim_single = sum(t.total_cycles for t in singlefold)
                    scalesim_cycles = run_scalesim_direct(
                        m, n, k, array, array, dataflow="os", sram_kb=SRAM_KB
                    )
                    delta_pred = (
                        tiles_m * tiles_n * (2 * array - 2) * (folds - 1)
                    )
                    ape = abs(tvsim_cycles - scalesim_cycles) / scalesim_cycles * 100.0
                    rows.append(
                        {
                            "dataflow": "os",
                            "array": array,
                            "m": m,
                            "n": n,
                            "k": k,
                            "k_folds": folds,
                            "tiles_m": tiles_m,
                            "tiles_n": tiles_n,
                            "tvsim_cycles": tvsim_cycles,
                            "tvsim_singlefold_cycles": tvsim_single,
                            "scalesim_cycles": scalesim_cycles,
                            "delta_measured": tvsim_cycles - scalesim_cycles,
                            "delta_predicted": delta_pred,
                            "ape_percent": ape,
                        }
                    )
                    print(
                        f"os array={array}x{array} M={m} N={n} K={k} "
                        f"folds={folds} APE={ape:.3f}% "
                        f"d_meas={tvsim_cycles - scalesim_cycles} d_pred={delta_pred}",
                        flush=True,
                    )
    return rows


def run_ws() -> list[dict]:
    rows = []
    for array in ARRAY_SIZES:
        for m in MS:
            for n in NS:
                for k in KS:
                    tiles = lower_weight_stationary_gemm(
                        f"a{array}_m{m}n{n}k{k}", m, n, k, array, array
                    )
                    num_tiles = len(tiles)
                    k_folds = math.ceil(k / array)
                    tvsim_cycles = sum(t.total_cycles for t in tiles)
                    scalesim_cycles = run_scalesim_direct(
                        m, n, k, array, array, dataflow="ws", sram_kb=SRAM_KB
                    )
                    # Both sides fold K physically; predicted gap is zero, and
                    # the bookkeeping law from the preregistered grid predicts
                    # the residual as -(num_tiles - 1).
                    ape = abs(tvsim_cycles - scalesim_cycles) / scalesim_cycles * 100.0
                    rows.append(
                        {
                            "dataflow": "ws",
                            "array": array,
                            "m": m,
                            "n": n,
                            "k": k,
                            "k_folds": k_folds,
                            "num_tiles": num_tiles,
                            "tvsim_cycles": tvsim_cycles,
                            "tvsim_singlefold_cycles": None,
                            "scalesim_cycles": scalesim_cycles,
                            "delta_measured": tvsim_cycles - scalesim_cycles,
                            "delta_predicted": 0,
                            "delta_predicted_bookkeeping": 1 - num_tiles,
                            "ape_percent": ape,
                        }
                    )
                    print(
                        f"ws array={array}x{array} M={m} N={n} K={k} "
                        f"tiles={num_tiles} APE={ape:.3f}% "
                        f"d_meas={tvsim_cycles - scalesim_cycles}",
                        flush=True,
                    )
    return rows


def main() -> None:
    os_rows = run_os()
    ws_rows = run_ws()
    rows = os_rows + ws_rows

    os_multifold = [r for r in os_rows if r["k_folds"] > 1]
    os_control = [
        {
            "ape_percent": abs(r["tvsim_singlefold_cycles"] - r["scalesim_cycles"])
            / r["scalesim_cycles"]
            * 100.0
        }
        for r in os_rows
    ]
    summary = {
        "os": {
            **stats(os_rows),
            "multifold_subset": stats(os_multifold),
            "delta_fit": residual_stats(os_rows),
            "singlefold_control_mape_percent": sum(
                r["ape_percent"] for r in os_control
            )
            / len(os_control),
            "singlefold_control_max_ape_percent": max(
                r["ape_percent"] for r in os_control
            ),
        },
        "ws": {
            **stats(ws_rows),
            "bookkeeping_fit": {
                "n": len(ws_rows),
                "exact_matches": sum(
                    1
                    for r in ws_rows
                    if r["delta_measured"] == r["delta_predicted_bookkeeping"]
                ),
                "max_abs_deviation_cycles": max(
                    abs(r["delta_measured"] - r["delta_predicted_bookkeeping"])
                    for r in ws_rows
                ),
            },
        },
    }
    result = {
        "evidence_status": "component_agreement_not_silicon_validation",
        "scalesim_version": "2.0.2",
        "study": "multifold_k_stress",
        "sram_kb_per_operand": SRAM_KB,
        "interface_bandwidth": "CALC",
        "grid": {
            "m": list(MS),
            "n": list(NS),
            "k": list(KS),
            "arrays": list(ARRAY_SIZES),
        },
        "n": len(rows),
        "summary": summary,
        "rows": rows,
    }
    evidence_dir = ROOT / "model_validation" / "evidence" / "tvsim_core"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "scalesim_multifold.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    lines = [
        "# TVSim–SCALE-Sim multi-fold K stress study",
        "",
        "- SCALE-Sim version: 2.0.2",
        "- Evidence scope: PE timing model comparison; not GPU/silicon validation.",
        "- TVSim fold depth K_t = array size; SCALE-Sim OS streams K continuously",
        "  (folds only M/N), SCALE-Sim WS folds K physically (row_fold = ceil(K/arr_row)).",
        f"- SRAM per operand: {SRAM_KB} kB; InterfaceBandwidth = CALC (compute-bound).",
        f"- Grid: M {list(MS)} x N {list(NS)} x K {list(KS)} x arrays "
        f"{list(ARRAY_SIZES)}; {len(rows)} cases total.",
        "",
        "## OS (output-stationary)",
        "",
        f"- MAPE (all {summary['os']['n']} cases): {summary['os']['mape_percent']:.3f}%",
        f"- p90 APE: {summary['os']['p90_ape_percent']:.3f}%",
        f"- MAPE (multi-fold subset, n={summary['os']['multifold_subset']['n']}): "
        f"{summary['os']['multifold_subset']['mape_percent']:.3f}%",
        "- Predicted gap: delta_pred = tiles_m * tiles_n * (E+F-2) * (K_f-1)",
        f"- Fit of measured gap to prediction: mean residual "
        f"{summary['os']['delta_fit']['mean_residual_cycles']:.3f} cycles, "
        f"range [{summary['os']['delta_fit']['min_residual_cycles']}, "
        f"{summary['os']['delta_fit']['max_residual_cycles']}], "
        f"max |residual| {summary['os']['delta_fit']['max_abs_residual_cycles']} cycles",
        f"- Single-fold control (TVSim tile_k=K vs SCALE-Sim): MAPE "
        f"{summary['os']['singlefold_control_mape_percent']:.3f}%, max APE "
        f"{summary['os']['singlefold_control_max_ape_percent']:.3f}%",
        "",
        "## WS (weight-stationary)",
        "",
        f"- MAPE (all {summary['ws']['n']} cases): {summary['ws']['mape_percent']:.3f}%",
        f"- p90 APE: {summary['ws']['p90_ape_percent']:.3f}%",
        f"- Bookkeeping law delta = -(num_tiles-1): exact on "
        f"{summary['ws']['bookkeeping_fit']['exact_matches']}/"
        f"{summary['ws']['bookkeeping_fit']['n']} cases, max |deviation| "
        f"{summary['ws']['bookkeeping_fit']['max_abs_deviation_cycles']} cycles",
        "",
        "## Case detail (OS)",
        "",
        "| Array | M | N | K | K_folds | TVSim | SCALE-Sim | d_meas | d_pred | APE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {r['array']} | {r['m']} | {r['n']} | {r['k']} | {r['k_folds']} | "
        f"{r['tvsim_cycles']} | {r['scalesim_cycles']} | {r['delta_measured']} | "
        f"{r['delta_predicted']} | {r['ape_percent']:.3f}% |"
        for r in os_rows
    )
    lines.extend(
        [
            "",
            "## Case detail (WS)",
            "",
            "| Array | M | N | K | Tiles | TVSim | SCALE-Sim | d_meas | d_book | APE |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| {r['array']} | {r['m']} | {r['n']} | {r['k']} | {r['num_tiles']} | "
        f"{r['tvsim_cycles']} | {r['scalesim_cycles']} | {r['delta_measured']} | "
        f"{r['delta_predicted_bookkeeping']} | {r['ape_percent']:.3f}% |"
        for r in ws_rows
    )
    (evidence_dir / "scalesim_multifold.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
