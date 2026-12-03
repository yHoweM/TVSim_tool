#!/usr/bin/env python3
"""Production-tier (32760-token Wan2.1-1.3B shape) hierarchical vs tile-compute
equivalence — crash-safe, leg-split version.

The previous single-process version died silently (SIGKILL, most likely
system-level memory pressure from co-tenant jobs on the shared machine) at
~65% of the tile-compute leg, losing 16.5 h. This version:

* runs ONE backend leg per invocation (--leg event_driven|hierarchical) so a
  death loses at most the current leg, not the whole tier;
* persists each leg's summary immediately after completion
  (model_validation/evidence/production_equiv_<leg>.json) and merges into
  model_validation/evidence/tvsim1_wan/hierarchical_equivalence.json once both legs exist;
* logs RSS with every block-execution progress line so a future death can be
  attributed (memory growth vs external kill);
* preserves the already-measured smallprod/mediumprod/bigprod entries in
  hierarchical_equivalence.json.

Usage:
  python model_validation/runners/tvsim1_wan/run_production_equivalence.py --leg hierarchical
  python model_validation/runners/tvsim1_wan/run_production_equivalence.py --leg event_driven
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.ir_generator.wan import WanConfig

EVIDENCE_DIR = ROOT / "model_validation" / "evidence" / "tvsim_core"
OUT_JSON = EVIDENCE_DIR / "hierarchical_equivalence.json"

SCALE = "production"
CONFIG = dict(
    model_name="Wan2.1-T2V-1.3B", visual_tokens=32760, hidden=1536,
    heads=12, head_dim=128, ffn_hidden=8960, blocks=2, text_len=512,
    text_dim=4096, cfg_branches=2, dtype="bf16",
)
EXECUTION = dict(
    tile_m=64, tile_n=64, tile_k=64, vector_chunk=64,
    cycle_ps=1_000,
    memory_latency_ps=1_000,
    max_outstanding=128,
    schedule_pattern="WHM",
    warmup_steps=1,
    fn_blocks=1,
    coarse_gemm=False,
    aggregate_folds=False,
)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


class _ProgressWanDispatcher(WanDispatcher):
    """One progress line (timestamp + RSS) per block execution."""

    def _simulate_block(self, block, step, branch, accumulator, **kwargs):
        print(
            f"    [{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
            f"block exec: step={step} branch={branch} block={block} "
            f"rss={_rss_gb():.1f}GB",
            flush=True,
        )
        return super()._simulate_block(block, step, branch, accumulator, **kwargs)


def summarize(result) -> dict:
    return {
        "gemm_macs": result.gemm_macs,
        "memory_bytes": result.memory_bytes,
        "makespan_ps": result.makespan_ps,
        "pe_busy_ps": result.busy_ps_by_resource["pe_array"],
        "operator_timing": {k: list(v) for k, v in result.operator_timing.items()},
        "executed_blocks_by_state": dict(result.executed_blocks_by_state),
    }


def leg_path(leg: str) -> Path:
    return EVIDENCE_DIR / f"production_equiv_{leg}.json"


def run_leg(leg: str) -> dict:
    config = WanConfig(**CONFIG)
    exec_cfg = WanExecutionConfig(pe_backend=leg, **EXECUTION)
    print(f"[leg start] {leg}  {datetime.now(timezone.utc).isoformat(timespec='seconds')}", flush=True)
    start = time.perf_counter()
    # Trace disabled: ~10^8 events at this scale; one TraceRecord per event
    # would dominate memory. Timing checks are trace-independent.
    result = _ProgressWanDispatcher(config, exec_cfg, trace_enabled=False).run()
    wall_s = time.perf_counter() - start
    summary = summarize(result)
    del result
    gc.collect()
    payload = {"wall_s": wall_s, "summary": summary,
               "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    leg_path(leg).write_text(json.dumps(payload), encoding="utf-8")
    print(f"[leg done ] {leg}  wall={wall_s:.2f}s  peak_rss={_rss_gb():.1f}GB -> {leg_path(leg)}", flush=True)
    return payload


def try_merge() -> None:
    legs = {}
    for leg in ("event_driven", "hierarchical"):
        p = leg_path(leg)
        if p.exists():
            legs[leg] = json.loads(p.read_text())
    if len(legs) < 2:
        print("[merge] waiting for both legs", flush=True)
        return
    ed, hi = legs["event_driven"]["summary"], legs["hierarchical"]["summary"]
    checks = {
        "gemm_macs": ed["gemm_macs"] == hi["gemm_macs"],
        "memory_bytes": ed["memory_bytes"] == hi["memory_bytes"],
        "makespan_ps": ed["makespan_ps"] == hi["makespan_ps"],
        "pe_busy_ps": ed["pe_busy_ps"] == hi["pe_busy_ps"],
        "operator_timing": ed["operator_timing"] == hi["operator_timing"],
        "executed_blocks_by_state": ed["executed_blocks_by_state"] == hi["executed_blocks_by_state"],
    }
    wall_ed = legs["event_driven"]["wall_s"]
    wall_hi = legs["hierarchical"]["wall_s"]
    record = {
        "config": CONFIG,
        "execution": {k: v for k, v in EXECUTION.items() if k.startswith(("tile", "coarse", "aggregate", "vector"))},
        "wall_s": {"event_driven": wall_ed, "hierarchical": wall_hi},
        "speedup_hierarchical": wall_ed / wall_hi if wall_hi > 0 else None,
        "values": {
            "gemm_macs": hi["gemm_macs"],
            "memory_bytes": hi["memory_bytes"],
            "makespan_ps": hi["makespan_ps"],
            "pe_busy_ps": hi["pe_busy_ps"],
            "operator_count": len(hi["operator_timing"]),
            "executed_blocks_by_state": hi["executed_blocks_by_state"],
        },
        "checks": checks,
        "all_exact": all(checks.values()),
    }
    existing = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    scales = existing.get("scales", {})
    scales[SCALE] = record
    out = {
        "evidence_status": "backend_equivalence_not_silicon_validation",
        "backends": ["event_driven", "hierarchical"],
        "trace_enabled": False,
        "all_exact": all(s["all_exact"] for s in scales.values()) if scales else False,
        "scales": scales,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    status = "EXACT" if record["all_exact"] else f"MISMATCH {checks}"
    print(
        f"[merge] {SCALE}: ed={wall_ed:.2f}s hi={wall_hi:.2f}s "
        f"speedup={record['speedup_hierarchical']:.2f}x  {status}  -> {OUT_JSON}",
        flush=True,
    )


def main() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--leg", choices=["event_driven", "hierarchical"], required=True)
    args = parser.parse_args()
    run_leg(args.leg)
    try_merge()


if __name__ == "__main__":
    main()
