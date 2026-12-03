#!/usr/bin/env python3
"""Hierarchical vs tile-compute backend equivalence evidence (for manuscript Fig. 3).

Runs three Wan-structure workloads of increasing scale through BOTH the
tile-compute (event_driven) and hierarchical PE backends with identical
tile-level lowering, and records:

* exact-match checks: gemm_macs, memory_bytes, makespan_ps, pe_busy_ps,
  operator timing windows, executed blocks by Cache-DiT state;
* wall-clock time per backend per scale (the scalability story);
  trace recording is disabled so wall-clock reflects simulation work only.

Scales (all production 64x64x64 tiles, W/H/M schedule; toy 4^3-tile tiers removed)
------
smallprod  512 tokens,  hidden 256,  ffn 1024, blocks 2, cfg 2
mediumprod 1024 tokens, hidden 512,  ffn 2048, blocks 2, cfg 2
bigprod    4096 tokens, hidden 1024, ffn 4096, blocks 2, cfg 2
          (structurally production-shaped; still tile-compute simulatable)
production 32760 tokens, hidden 1536, ffn 8960, blocks 2, cfg 2
          (true Wan2.1-1.3B production shape, only the block count reduced
          from 30 to 2 so the tile-compute backend stays simulatable;
          run only via --include-production, tile-compute leg takes hours)

Usage: python model_validation/runners/tvsim1_wan/run_hierarchical_equivalence.py [--include-production]

Output: model_validation/evidence/tvsim1_wan/hierarchical_equivalence.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.ir_generator.wan import WanConfig

SCALES = {
    "smallprod": dict(
        config=dict(
            model_name="Wan-smallprod-equiv", visual_tokens=512, hidden=256,
            heads=4, head_dim=64, ffn_hidden=1024, blocks=2, text_len=32,
            text_dim=64, cfg_branches=2, dtype="bf16",
        ),
        execution=dict(tile_m=64, tile_n=64, tile_k=64, vector_chunk=64),
    ),
    "mediumprod": dict(
        config=dict(
            model_name="Wan-mediumprod-equiv", visual_tokens=1024, hidden=512,
            heads=8, head_dim=64, ffn_hidden=2048, blocks=2, text_len=32,
            text_dim=128, cfg_branches=2, dtype="bf16",
        ),
        execution=dict(tile_m=64, tile_n=64, tile_k=64, vector_chunk=64),
    ),
    "bigprod": dict(
        config=dict(
            model_name="Wan-bigprod-equiv", visual_tokens=4096, hidden=1024,
            heads=16, head_dim=64, ffn_hidden=4096, blocks=2, text_len=32,
            text_dim=256, cfg_branches=2, dtype="bf16",
        ),
        execution=dict(tile_m=64, tile_n=64, tile_k=64, vector_chunk=64),
    ),
    # True Wan2.1-1.3B production shape (480P): identical model dimensions,
    # only blocks reduced 30 -> 2 to keep the tile-compute backend simulatable.
    "production": dict(
        config=dict(
            model_name="Wan2.1-T2V-1.3B", visual_tokens=32760, hidden=1536,
            heads=12, head_dim=128, ffn_hidden=8960, blocks=2, text_len=512,
            text_dim=4096, cfg_branches=2, dtype="bf16",
        ),
        execution=dict(tile_m=64, tile_n=64, tile_k=64, vector_chunk=64),
    ),
}

EXECUTION_DEFAULTS = dict(
    cycle_ps=1_000,
    memory_latency_ps=1_000,
    max_outstanding=128,
    schedule_pattern="WHM",
    warmup_steps=1,
    fn_blocks=1,
    coarse_gemm=False,
    aggregate_folds=False,
)


def run_once(config: WanConfig, execution: dict, pe_backend: str):
    exec_cfg = WanExecutionConfig(pe_backend=pe_backend, **execution)
    start = time.perf_counter()
    # Trace disabled: at production scale tile-compute emits ~10^8 events and
    # one TraceRecord per event would dominate memory; timing checks are
    # trace-independent, and production runs likewise use --no-trace.
    result = WanDispatcher(config, exec_cfg, trace_enabled=False).run()
    wall_s = time.perf_counter() - start
    return result, wall_s


def compare(scale: str) -> dict:
    spec = SCALES[scale]
    config = WanConfig(**spec["config"])
    execution = {**EXECUTION_DEFAULTS, **spec["execution"]}

    result_ed, wall_ed = run_once(config, execution, "event_driven")
    result_hi, wall_hi = run_once(config, execution, "hierarchical")

    checks = {
        "gemm_macs": result_ed.gemm_macs == result_hi.gemm_macs,
        "memory_bytes": result_ed.memory_bytes == result_hi.memory_bytes,
        "makespan_ps": result_ed.makespan_ps == result_hi.makespan_ps,
        "pe_busy_ps": (
            result_ed.busy_ps_by_resource["pe_array"]
            == result_hi.busy_ps_by_resource["pe_array"]
        ),
        "operator_timing": result_ed.operator_timing == result_hi.operator_timing,
        "executed_blocks_by_state": (
            result_ed.executed_blocks_by_state == result_hi.executed_blocks_by_state
        ),
    }
    record = {
        "config": spec["config"],
        "execution": {k: v for k, v in execution.items() if k.startswith(("tile", "coarse", "aggregate", "vector"))},
        "wall_s": {"event_driven": wall_ed, "hierarchical": wall_hi},
        "speedup_hierarchical": wall_ed / wall_hi if wall_hi > 0 else None,
        "values": {
            "gemm_macs": result_hi.gemm_macs,
            "memory_bytes": result_hi.memory_bytes,
            "makespan_ps": result_hi.makespan_ps,
            "pe_busy_ps": result_hi.busy_ps_by_resource["pe_array"],
            "operator_count": len(result_hi.operator_timing),
            "executed_blocks_by_state": result_hi.executed_blocks_by_state,
        },
        "checks": checks,
        "all_exact": all(checks.values()),
    }
    status = "EXACT" if record["all_exact"] else f"MISMATCH {checks}"
    print(
        f"{scale:9s} ed={wall_ed:7.2f}s hi={wall_hi:6.2f}s "
        f"speedup={record['speedup_hierarchical']:7.2f}x  {status}",
        flush=True,
    )
    return record


def main() -> None:
    include_production = "--include-production" in sys.argv
    selected = [
        scale
        for scale in SCALES
        if include_production or scale != "production"
    ]
    scales = {scale: compare(scale) for scale in selected}
    out = {
        "evidence_status": "backend_equivalence_not_silicon_validation",
        "backends": ["event_driven", "hierarchical"],
        "all_exact": all(s["all_exact"] for s in scales.values()),
        "scales": scales,
    }
    path = ROOT / "model_validation" / "evidence" / "tvsim_core" / "hierarchical_equivalence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"all_exact={out['all_exact']}  -> {path}")


if __name__ == "__main__":
    main()
