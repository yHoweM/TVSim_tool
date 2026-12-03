#!/usr/bin/env python3
"""Run a small full-event analytical-versus-Ramulator LPDDR5 paired case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.ir_generator.wan import WanConfig


def _workload(tokens: int, hidden: int, blocks: int) -> WanConfig:
    heads = 1
    if hidden % heads:
        raise ValueError("hidden must be divisible by heads")
    return WanConfig(
        model_name="ramulator-paired-microcase",
        visual_tokens=tokens,
        hidden=hidden,
        heads=heads,
        head_dim=hidden // heads,
        ffn_hidden=hidden * 2,
        blocks=blocks,
        text_len=2,
        text_dim=4,
        cfg_branches=1,
        dtype="bf16",
    )


def _graph() -> ResourceGraph:
    return ResourceGraph(ResourceGraphConfig(
        num_cores=1, pe_rows=4, pe_cols=4, cycle_ps=1_000, dtype="int8",
        retain_event_history=False, sram_capacity_bytes=1 << 20,
        sram_num_banks=4, sram_latency_ps=20, sram_bank_queue_depth=64,
        sram_interleave_bytes=4, local_sram_capacity_bytes=1 << 16,
        local_sram_num_banks=4, local_sram_latency_ps=20,
        local_sram_bank_queue_depth=64, local_sram_interleave_bytes=4,
        system_dma_burst_bytes=32, system_dma_max_outstanding=8,
        system_dma_queue_depth=32, dma_burst_bytes=32,
        dma_max_outstanding=8, dma_queue_depth=32, noc_credits=8,
    ))


def _run(backend: str, workload: WanConfig):
    execution = WanExecutionConfig(
        tile_m=4, tile_n=4, tile_k=4, vector_chunk=4,
        aggregate_folds=False, coarse_vector=False, coarse_gemm=False,
        memory_timing_mode="tile_events", tile_buffer_slots=2,
        cycle_ps=1_000, memory_latency_ps=10_000, hb_wmem_latency_ps=10_000,
        lpddr5_bandwidth_bytes_per_ps=0.001,
        hb_wmem_bandwidth_bytes_per_ps=0.001, max_outstanding=8,
        schedule_pattern="W", warmup_steps=1, fn_blocks=1,
        attention_mode="fused_tiled", attention_kv_tile=4,
        gemm_element_bytes=1, static_weight_element_bytes=2,
        attention_element_bytes=1, local_sram_capacity_bytes=1 << 16,
        lpddr5_backend=backend, deterministic_cycle_skipping=False,
    )
    result = WanDispatcher(workload, execution, resource_graph=_graph(), trace_enabled=False).run()
    return {
        "backend": backend,
        "makespan_ps": result.makespan_ps,
        "makespan_us": result.makespan_ps * 1e-6,
        "memory_bytes": result.memory_bytes,
        "traffic_bytes": result.memory_bytes_by_space,
        "memory_bytes_by_space": result.memory_bytes_by_space,
        "gemm_macs": result.gemm_macs,
        "vector_elements": result.vector_elements,
        "busy_ps_by_resource": result.busy_ps_by_resource,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "model_validation/evidence/tvsim1_wan/ramulator_paired_microcase.json")
    args = parser.parse_args()
    workload = _workload(args.tokens, args.hidden, args.blocks)
    analytical = _run("fixed", workload)
    ramulator = _run("ramulator", workload)
    gap = (ramulator["makespan_ps"] - analytical["makespan_ps"]) / analytical["makespan_ps"] * 100
    payload = {
        "evidence_status": "paired_full_event_ramulator_microcase",
        "scope": "one-block tile-event Wan-shaped workload with identical workload and resource graph",
        "workload": {"visual_tokens": args.tokens, "hidden": args.hidden, "heads": 1, "head_dim": args.hidden, "ffn_hidden": args.hidden * 2, "blocks": args.blocks},
        "analytical": analytical,
        "ramulator": ramulator,
        "makespan_gap_percent": gap,
        "invariants_exact": {
            "memory_bytes": analytical["memory_bytes"] == ramulator["memory_bytes"],
            "memory_bytes_by_space": analytical["memory_bytes_by_space"] == ramulator["memory_bytes_by_space"],
            "gemm_macs": analytical["gemm_macs"] == ramulator["gemm_macs"],
            "vector_elements": analytical["vector_elements"] == ramulator["vector_elements"],
        },
        "not_established": [
            "production Wan 1.3B/14B timing",
            "3D HBF command accuracy",
            "paired production-scale speedup or energy",
        ],
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["all_checks_pass"] = all(payload["invariants_exact"].values())
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "makespan_gap_percent": gap, "invariants_exact": payload["all_checks_pass"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
