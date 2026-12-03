#!/usr/bin/env python3
"""Exact deterministic cycle-skip evidence on a full-event GEMM transition.

The fixture preserves the production 64x64 tile and memory hierarchy while
varying only the M dimension. It intentionally excludes the full Wan attention
DAG, so the result isolates cycle-skip state equivalence from quadratic model
event volume.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import (
    DiTDispatcher,
    _RunAccumulator,
    _accumulator_snapshot,
    _fast_forward_accumulator,
    _TraceMarker,
)
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.deterministic_cycle_skip import (
    capture_cycle_boundary,
    fast_forward_cycles,
)
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter


def _workload(tokens: int) -> WorkloadIR:
    return WorkloadIR(
        "1.0",
        (
            TensorIR("a", (tokens, 64), "int8"),
            TensorIR("b", (64, 64), "int8"),
            TensorIR("c", (tokens, 64), "int8", producer="gemm"),
        ),
        (OpIR("gemm", "gemm", ("a", "b"), ("c",), attrs={"m": tokens, "n": 64, "k": 64}),),
        {"dtype": "int8", "block_index": 0},
    )


def _lowering() -> LoweringConfig:
    return LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=1, memory_timing_mode="tile_events", tile_buffer_slots=2,
    )


def _graph() -> ResourceGraph:
    return ResourceGraph(ResourceGraphConfig(
        num_cores=2, pe_rows=64, pe_cols=64, cycle_ps=1_000, dtype="int8",
        retain_event_history=False, sram_capacity_bytes=1 << 24,
        sram_num_banks=16, sram_latency_ps=307, sram_bank_queue_depth=128,
        sram_interleave_bytes=64, local_sram_capacity_bytes=1 << 20,
        local_sram_num_banks=4, local_sram_latency_ps=307,
        local_sram_bank_queue_depth=128, local_sram_interleave_bytes=64,
        system_dma_burst_bytes=64, system_dma_max_outstanding=32,
        system_dma_queue_depth=128, dma_burst_bytes=64,
        dma_max_outstanding=32, dma_queue_depth=128, noc_credits=32,
    ))


def _dispatcher(graph: ResourceGraph) -> DiTDispatcher:
    router = MemoryRouter(create_memory_backends(
        fixed_latency_ps=10_000, max_outstanding=32,
        bandwidth_bytes_per_ps=0.0064, sram_capacity_bytes=1 << 24,
        sram_bandwidth_bytes_per_ps=1.0, sram_read_latency_ps=307,
        sram_write_latency_ps=307, sram_max_outstanding=128,
    ))
    return DiTDispatcher(
        (), _lowering(), 1_000, router,
        resource_graph=graph, scheduler=RoundRobinScheduler(graph.num_cores),
        trace_enabled=False,
    )


def _run_transition(tokens: int, repetitions: int, *, skip: bool) -> dict:
    graph = _graph()
    dispatcher = _dispatcher(graph)
    block = lower_dit_block(_workload(tokens), _lowering())
    kernel = EventKernel(trace_enabled=False)
    dispatcher.memory_router.register_backends(kernel)
    graph.register(kernel)
    marker = _TraceMarker()
    kernel.register(marker)
    accumulator = _RunAccumulator()
    component_names = kernel.component_names
    previous_boundary = None
    previous_accumulator = None
    explicit_count = 0
    skipped_count = 0
    start = time.perf_counter()
    for iteration in range(repetitions):
        dispatcher._simulate_block_tile_events(
            block, 0, 0, accumulator, f"iter{iteration}.", kernel, False, marker
        )
        explicit_count += 1
        kernel.prune_ready_tokens()
        boundary = capture_cycle_boundary(kernel, component_names)
        current_accumulator = _accumulator_snapshot(accumulator)
        if skip and previous_boundary is not None:
            requested = repetitions - iteration - 1
            safe = fast_forward_cycles(kernel, previous_boundary, boundary, requested)
            if safe:
                _fast_forward_accumulator(
                    accumulator, previous_accumulator, current_accumulator, safe
                )
                skipped_count += safe
                explicit_count -= safe
                break
        previous_boundary = boundary
        previous_accumulator = current_accumulator
    return {
        "tokens": tokens,
        "makespan_ps": accumulator.now_ps,
        "memory_bytes": accumulator.memory_bytes,
        "memory_bytes_by_space": accumulator.memory_bytes_by_space,
        "gemm_macs": accumulator.gemm_macs,
        "busy_ps": {
            "pe": accumulator.pe_busy_ps,
            "vector": accumulator.vector_busy_ps,
            "memory": accumulator.memory_busy_ps,
            "per_core_pe": accumulator.per_core_pe_busy_ps,
        },
        "explicit_transitions": explicit_count,
        "skipped_transitions": skipped_count,
        "wall_seconds": time.perf_counter() - start,
    }


def run_case(tokens: int) -> dict:
    explicit = _run_transition(tokens, 3, skip=False)
    skipped = _run_transition(tokens, 3, skip=True)
    fields = ("makespan_ps", "memory_bytes", "memory_bytes_by_space", "gemm_macs", "busy_ps")
    mismatches = {field: {"explicit": explicit[field], "skipped": skipped[field]}
                  for field in fields if explicit[field] != skipped[field]}
    transition_payload = {
        "tokens": tokens,
        "explicit": explicit,
        "skipped": skipped,
        "mismatches": mismatches,
    }
    transition_payload["transition_digest"] = sha256(
        json.dumps(transition_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    transition_payload["all_checks_pass"] = not mismatches and skipped["skipped_transitions"] > 0
    return transition_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[512, 1024, 4096])
    parser.add_argument("--output", type=Path, default=ROOT / "model_validation/evidence/tvsim1_wan/deterministic_cycle_skip_validation.json")
    args = parser.parse_args()
    cases = [run_case(tokens) for tokens in args.tokens]
    payload = {
        "evidence_status": "compact_full_event_gemm_cycle_skip_equivalence",
        "scope": "three repeated 64x64 tile-event GEMM transitions",
        "cases": cases,
        "all_checks_pass": all(case["all_checks_pass"] for case in cases),
        "not_established": [
            "full Wan attention-DAG equivalence",
            "production Wan 1.3B/14B makespan",
            "Ramulator-backed paired 2D/3D speedup",
            "energy or average power",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_checks_pass": payload["all_checks_pass"], "output": str(args.output)}, indent=2))
    return 0 if payload["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
