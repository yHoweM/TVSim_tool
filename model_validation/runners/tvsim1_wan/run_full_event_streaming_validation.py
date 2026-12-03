#!/usr/bin/env python3
"""Validate bounded full-event generation and audit production task scale."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
import tracemalloc
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator, _TraceMarker
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.inputs import load_ai_workload_config, load_hardware_config
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.ir_generator.wan import build_wan_block
from tvsim_core.lowering.dit_block import (
    LoweredDiTBlock,
    LoweringConfig,
    lower_dit_block,
)
from tvsim_core.lowering.task_memory import OperatorTaskMemorySchedule
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter
from tvsim_core.dispatch.dispatcher import WanExecutionConfig


EVIDENCE = ROOT / "model_validation" / "evidence" / "tvsim_core" / "full_event_streaming_validation.json"


def _gemm_workload(m: int = 8, n: int = 8, k: int = 8) -> WorkloadIR:
    return WorkloadIR(
        "1.0",
        (
            TensorIR("a", (m, k), "int8"),
            TensorIR("b", (k, n), "int8"),
            TensorIR("c", (m, n), "int8", producer="gemm"),
        ),
        (
            OpIR(
                "gemm",
                "gemm",
                ("a", "b"),
                ("c",),
                attrs={"m": m, "n": n, "k": k},
            ),
        ),
        {"dtype": "int8", "block_index": 0},
    )


def _micro_lowering() -> LoweringConfig:
    return LoweringConfig(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=4,
        element_bytes=1,
        memory_timing_mode="tile_events",
        tile_buffer_slots=2,
    )


def _simulate_lowered(
    block: LoweredDiTBlock, *, global_sram_bytes: int = 1 << 20
) -> tuple[_RunAccumulator, EventKernel]:
    graph_config = ResourceGraphConfig(
        num_cores=2,
        pe_rows=4,
        pe_cols=4,
        cycle_ps=1_000,
        dtype="int8",
        sram_capacity_bytes=global_sram_bytes,
        sram_num_banks=4,
        sram_latency_ps=500,
        sram_bank_queue_depth=64,
        sram_interleave_bytes=4,
        local_sram_capacity_bytes=1 << 16,
        local_sram_num_banks=4,
        local_sram_latency_ps=500,
        local_sram_bank_queue_depth=64,
        local_sram_interleave_bytes=4,
        system_dma_burst_bytes=4,
        system_dma_max_outstanding=8,
        system_dma_queue_depth=32,
        dma_burst_bytes=4,
        dma_max_outstanding=8,
        dma_queue_depth=32,
        noc_credits=16,
    )
    graph = ResourceGraph(graph_config)
    router = MemoryRouter(
        create_memory_backends(fixed_latency_ps=10, max_outstanding=128)
    )
    dispatcher = DiTDispatcher(
        (_gemm_workload(),),
        _micro_lowering(),
        graph_config.cycle_ps,
        router,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(graph.num_cores),
        trace_enabled=True,
    )
    kernel = EventKernel(trace_enabled=True)
    router.register_backends(kernel)
    graph.register(kernel)
    marker = _TraceMarker()
    kernel.register(marker)
    accumulator = _RunAccumulator()
    dispatcher._simulate_block_tile_events(
        block,
        0,
        0,
        accumulator,
        "s0.b0.",
        kernel,
        False,
        marker,
    )
    return accumulator, kernel


def _trace_digest(kernel: EventKernel) -> str:
    assert kernel.trace is not None
    rows = [
        (record.time_ps, record.target, record.kind, repr(record.payload))
        for record in kernel.trace.records
    ]
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _micro_equivalence() -> dict[str, Any]:
    streamed_block = lower_dit_block(_gemm_workload(), _micro_lowering())
    streamed_operator = streamed_block.operators[0]
    eager_operator = replace(
        streamed_operator,
        tasks=tuple(streamed_operator.tasks),
        task_memory_schedule=OperatorTaskMemorySchedule(
            streamed_operator.task_memory_schedule.buffers,
            tuple(streamed_operator.task_memory_schedule.tasks),
        ),
        task_stream=None,
    )
    eager_block = replace(streamed_block, operators=(eager_operator,))
    streamed, streamed_kernel = _simulate_lowered(streamed_block)
    eager, eager_kernel = _simulate_lowered(eager_block)
    comparisons = {
        "task_ids": [
            getattr(task, "tile_id", None) or task.instruction_id
            for task in streamed_operator.tasks
        ]
        == [
            getattr(task, "tile_id", None) or task.instruction_id
            for task in eager_operator.tasks
        ],
        "makespan_ps": streamed.now_ps == eager.now_ps,
        "gemm_macs": streamed.gemm_macs == eager.gemm_macs,
        "memory_bytes_by_space": (
            streamed.memory_bytes_by_space == eager.memory_bytes_by_space
        ),
        "local_sram_bytes": (
            streamed.local_sram_read_bytes,
            streamed.local_sram_write_bytes,
        )
        == (eager.local_sram_read_bytes, eager.local_sram_write_bytes),
        "rf_bytes": (streamed.rf_read_bytes, streamed.rf_write_bytes)
        == (eager.rf_read_bytes, eager.rf_write_bytes),
        "per_core_pe_busy_ps": (
            streamed.per_core_pe_busy_ps == eager.per_core_pe_busy_ps
        ),
        "trace_digest": _trace_digest(streamed_kernel) == _trace_digest(eager_kernel),
    }
    stream_snapshot = next(
        snapshot
        for name, snapshot in streamed_kernel.snapshot()["components"].items()
        if name.startswith("tile_event_executor")
    )
    return {
        "task_count": len(streamed_operator.tasks),
        "streamed_makespan_ps": streamed.now_ps,
        "eager_makespan_ps": eager.now_ps,
        "streamed_trace_sha256": _trace_digest(streamed_kernel),
        "eager_trace_sha256": _trace_digest(eager_kernel),
        "stream_executor": {
            "completed_tasks": stream_snapshot["completed_tasks"],
            "peak_active_tasks": stream_snapshot["peak_active_tasks"],
            "sources_exhausted": stream_snapshot["stream_sources_exhausted"],
        },
        "checks": comparisons,
        "all_checks_pass": all(comparisons.values()),
    }


def _token_lifetime_scaling() -> dict[str, Any]:
    observations = []
    for size in (8, 16, 32):
        block = lower_dit_block(_gemm_workload(size, size, 8), _micro_lowering())
        _accumulator, kernel = _simulate_lowered(block, global_sram_bytes=64)
        snapshot = kernel.snapshot()
        executor = next(
            component
            for name, component in snapshot["components"].items()
            if name.startswith("tile_event_executor")
        )
        observations.append(
            {
                "matrix_size": size,
                "completed_tasks": executor["completed_tasks"],
                "peak_tokens": snapshot["peak_tokens"],
                "live_tokens_after_operator": len(snapshot["tokens"]),
                "retired_tokens": snapshot["retired_tokens"],
            }
        )
    return {
        "global_sram_bytes": 64,
        "observations": observations,
        "all_checks_pass": (
            [item["completed_tasks"] for item in observations] == [8, 32, 128]
            and max(item["peak_tokens"] for item in observations) <= 45
            and {item["live_tokens_after_operator"] for item in observations} == {12}
        ),
    }
def _production_lowering(profile: str) -> tuple[Any, Any, LoweredDiTBlock, float, int]:
    workload = load_ai_workload_config(profile)
    hardware = load_hardware_config("modeled_asic_3d")
    execution = WanExecutionConfig.from_workload_and_hardware(workload, hardware=hardware)
    wan = workload.to_wan_config()
    lowering = LoweringConfig(
        tile_m=execution.tile_m,
        tile_n=execution.tile_n,
        tile_k=execution.tile_k,
        vector_chunk=execution.vector_chunk,
        element_bytes=wan.element_bytes,
        gemm_element_bytes=execution.gemm_element_bytes,
        static_weight_element_bytes=execution.static_weight_element_bytes,
        attention_element_bytes=execution.attention_element_bytes,
        memory_timing_mode="tile_events",
        tile_buffer_slots=execution.tile_buffer_slots,
        attention_mode=execution.attention_mode,
        shared_lpddr5_2d=execution.shared_lpddr5_2d,
        stage_through_sram=execution.stage_through_sram,
        sram_capacity_bytes=execution.sram_capacity_bytes,
        q_block_size=execution.tile_m,
        kv_block_size=execution.attention_kv_tile,
        local_sram_capacity_bytes=execution.local_sram_capacity_bytes,
        local_sram_banks=execution.local_sram_banks,
        local_sram_interleave_bytes=execution.local_sram_interleave_bytes,
        cluster_weight_buffer_capacity_bytes=(
            execution.cluster_weight_buffer_capacity_bytes
        ),
        cluster_weight_buffer_banks=execution.cluster_weight_buffer_banks,
        cluster_weight_buffer_interleave_bytes=(
            execution.cluster_weight_buffer_interleave_bytes
        ),
        hb_wmem_direct_to_local_sram=execution.hb_wmem_direct_to_local_sram,
    )
    tracemalloc.start()
    start = perf_counter()
    block = lower_dit_block(build_wan_block(wan, 0), lowering)
    elapsed = perf_counter() - start
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return workload, execution, block, elapsed, peak


def _waves(block: LoweredDiTBlock) -> tuple[tuple[Any, ...], ...]:
    pending = {operator.op_id: operator for operator in block.operators}
    completed: set[str] = set()
    waves = []
    while pending:
        ready = tuple(
            operator
            for operator in block.operators
            if operator.op_id in pending and set(operator.dependencies) <= completed
        )
        if not ready:
            raise RuntimeError("production lowering dependency deadlock")
        waves.append(ready)
        for operator in ready:
            pending.pop(operator.op_id)
            completed.add(operator.op_id)
    return tuple(waves)


def _production_preflight(profile: str) -> dict[str, Any]:
    workload, execution, block, elapsed, peak = _production_lowering(profile)
    operators = []
    for operator in block.operators:
        source = operator.task_stream
        operators.append(
            {
                "op_id": operator.op_id,
                "kind": operator.kind,
                "task_count": source.task_count if source is not None else len(operator.tasks),
                "group_count": source.group_count if source is not None else None,
                "max_group_tasks": (
                    source.max_group_task_count if source is not None else len(operator.tasks)
                ),
                "lazy": source is not None and not isinstance(operator.tasks, tuple),
            }
        )
    one_block_tasks = sum(item["task_count"] for item in operators)
    total_tasks = one_block_tasks * workload.model["blocks"] * workload.cfg_branches
    cores = 8
    slots = execution.tile_buffer_slots
    max_wave_generated_tasks = max(
        sum(
            min(cores, operator.task_stream.group_count)
            * operator.task_stream.max_group_task_count
            for operator in wave
        )
        for wave in _waves(block)
    )
    max_wave_active_tasks = max(len(wave) * cores * slots for wave in _waves(block))
    return {
        "profile": profile,
        "visual_tokens": workload.visual_tokens,
        "blocks": workload.model["blocks"],
        "cfg_branches": workload.cfg_branches,
        "operators_per_block": len(operators),
        "tasks_per_block": one_block_tasks,
        "tasks_per_warmup_step": total_tasks,
        "lowering_wall_s": elapsed,
        "lowering_peak_tracemalloc_bytes": peak,
        "max_group_tasks": max(item["max_group_tasks"] for item in operators),
        "max_wave_generated_tasks_bound": max_wave_generated_tasks,
        "max_wave_active_tasks_bound": max_wave_active_tasks,
        "all_operators_lazy": all(item["lazy"] for item in operators),
        "operators": operators,
    }


def run_validation() -> dict[str, Any]:
    micro = _micro_equivalence()
    token_scaling = _token_lifetime_scaling()
    production = {
        profile: _production_preflight(profile)
        for profile in ("wan21_1_3b_480p", "wan21_14b_480p")
    }
    expected_tasks = {
        "wan21_1_3b_480p": 3_540_909,
        "wan21_14b_480p": 136_707_240,
    }
    production_checks = {
        profile: (
            item["tasks_per_block"] == expected_tasks[profile]
            and item["all_operators_lazy"]
            and item["max_group_tasks"] <= 4_608
        )
        for profile, item in production.items()
    }
    return {
        "evidence_type": "bounded_full_event_task_generation",
        "event_semantics": "all task and memory events retained; only Python materialization is lazy",
        "micro_eager_streaming_equivalence": micro,
        "token_lifetime_scaling": token_scaling,
        "production_preflight": production,
        "production_checks": production_checks,
        "all_checks_pass": (
            micro["all_checks_pass"]
            and token_scaling["all_checks_pass"]
            and all(production_checks.values())
        ),
    }


def main() -> int:
    payload = run_validation()
    EVIDENCE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
