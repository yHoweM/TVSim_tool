"""Smoke test for the modeled energy + PPA pipeline.

Runs both ``run_energy`` and ``run_ppa`` on the tiny fixture + modeled ASIC
config and prints a compact human-readable report to stdout.  Designed for
manual eyeballing before running the full inputs::

    python -m tvsim_core.energy.modeled.smoke.run_smoke

A non-zero exit code is returned if any sanity assertion fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tvsim_core.energy.modeled.run_energy import evaluate_energy
from tvsim_core.energy.modeled.run_ppa import evaluate_ppa

SMOKE_WORKLOAD = "tiny_dit"
SMOKE_HARDWARE = "modeled_asic_3d"


def _check(cond: bool, msg: str) -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    return cond


def main() -> int:
    print(f"=== smoke: {SMOKE_WORKLOAD} x {SMOKE_HARDWARE} ===\n")

    ok = True

    print("--- energy ---")
    try:
        e = evaluate_energy(SMOKE_WORKLOAD, SMOKE_HARDWARE)
        print(f"  makespan_ms      = {e['makespan_ms']:.6f}")
        print(f"  gemm_macs        = {e['gemm_macs']}")
        print(f"  vector_elements  = {e['vector_elements']}")
        print(f"  memory_by_space  = {e['memory_bytes_by_space']}")
        et = e["energy_total_pj"]
        print(f"  energy_total_pj  = low={et['low']:.3e} typical={et['typical']:.3e} high={et['high']:.3e}")
        print(f"  by_component_pj  = { {k: round(v['typical'], 1) for k, v in e['energy_by_component_pj'].items()} }")

        ok &= _check(e["makespan_ms"] > 0, "makespan > 0")
        ok &= _check(e["gemm_macs"] > 0, "gemm_macs > 0")
        ok &= _check(et["typical"] > 0, "energy typical > 0")
        ok &= _check(et["low"] <= et["typical"] <= et["high"], "energy low <= typical <= high")
        ok &= _check("pe_array" in e["energy_by_component_pj"], "pe_array component present")
    except Exception as exc:
        ok = False
        print(f"  [FAIL] energy evaluation raised: {exc!r}")

    print("\n--- ppa ---")
    try:
        p = evaluate_ppa(SMOKE_HARDWARE)
        a = p["area"]
        pw = p["power_estimate"]
        print(f"  compute_die_mm2  = {a['compute_die_mm2']}")
        print(f"  io_die_mm2       = {a['io_die_mm2']}")
        print(f"  total_die_mm2    = {a['total_die_mm2']}")
        print(f"  peak_tops_int8   = {a['peak_tops_int8']}")
        print(f"  total_typical_w  = {pw['total_typical_w']}")
        print(f"  power breakdown  = mac={pw['mac_w']}W vec={pw['vector_w']}W hb={pw['hb_wmem_w']}W lp={pw['lpddr5_w']}W")

        ok &= _check(a["total_die_mm2"] > 0, "total area > 0")
        ok &= _check(a["compute_die_mm2"] > 0, "compute die area > 0")
        ok &= _check(a["peak_tops_int8"] is not None and a["peak_tops_int8"] > 0, "peak TOPS > 0")
        ok &= _check(pw["total_typical_w"] > 0, "total power > 0")
    except Exception as exc:
        ok = False
        print(f"  [FAIL] ppa evaluation raised: {exc!r}")

    print(f"\n=== smoke {'PASSED' if ok else 'FAILED'} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
