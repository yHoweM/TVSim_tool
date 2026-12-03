#!/usr/bin/env python3
"""Validate the complete TVSim staging path against an independent schedule.

The oracle is a max-plus recurrence over a deliberately small one-GEMM
workload.  It does not call TVSim resource timing helpers.  Two configurations
cover parallel banks and forced shared-bus/SRAM contention, and every staging
completion timestamp is compared before the final scheduled makespan.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.lowering.dit_block import LoweringConfig
from tvsim_core.memory.fixed_latency import FixedLatencyMemory
from tvsim_core.memory.interface import MemorySpace
from tvsim_core.memory.router import MemoryRouter


DEFAULT_OUTPUT = (
    ROOT / "model_validation" / "evidence" / "tvsim_core" / "system_path_golden_validation.json"
)

LPDDR5_LATENCY_PS = 100
HB_WMEM_LATENCY_PS = 80
GLOBAL_SRAM_LATENCY_PS = 20
LOCAL_SRAM_LATENCY_PS = 15
NOC_RETURN_LATENCY_PS = 5
CYCLE_PS = 10
OPERAND_BYTES = 16


def _workload() -> WorkloadIR:
    return WorkloadIR(
        schema_version="1.0",
        tensors=(
            TensorIR(tensor_id="activation", shape=(4, 4), dtype="int8"),
            TensorIR(
                tensor_id="output",
                shape=(4, 4),
                dtype="int8",
                producer="golden_gemm",
            ),
        ),
        ops=(
            OpIR(
                op_id="golden_gemm",
                kind="gemm",
                inputs=("activation",),
                outputs=("output",),
                attrs={"m": 4, "n": 4, "k": 4},
            ),
        ),
        metadata={"dtype": "int8", "block_index": 0},
    )


def _expected_timestamps(serialized_contention: bool) -> dict[str, int]:
    """Independent max-plus schedule for the fixed workload contract."""

    timestamps: dict[str, int] = {}
    now = max(LPDDR5_LATENCY_PS, HB_WMEM_LATENCY_PS)
    timestamps["offchip_read_done"] = now

    read_count = 2
    if serialized_contention:
        now += read_count * (GLOBAL_SRAM_LATENCY_PS + NOC_RETURN_LATENCY_PS)
    else:
        now += GLOBAL_SRAM_LATENCY_PS + NOC_RETURN_LATENCY_PS
    timestamps["global_sram_stage_done"] = now

    now += read_count * LOCAL_SRAM_LATENCY_PS if serialized_contention else LOCAL_SRAM_LATENCY_PS
    timestamps["local_sram_stage_done"] = now

    # Both 16 B operands enter through the single 128-bit RF write port.
    # Same-direction requests serialize even when SRAM banks are parallel.
    now += read_count * CYCLE_PS
    timestamps["register_file_load_done"] = now

    fill_cycles = 4 - 1
    body_cycles = 4
    drain_cycles = 4 - 1
    now += (fill_cycles + body_cycles + drain_cycles) * CYCLE_PS
    timestamps["compute_done"] = now

    now += CYCLE_PS
    timestamps["register_file_drain_done"] = now

    now += LOCAL_SRAM_LATENCY_PS
    timestamps["local_sram_drain_done"] = now

    now += GLOBAL_SRAM_LATENCY_PS
    timestamps["global_sram_drain_done"] = now

    now += LPDDR5_LATENCY_PS
    timestamps["offchip_write_done"] = now
    timestamps["scheduled_makespan"] = now
    return timestamps


def _resource_config(serialized_contention: bool) -> ResourceGraphConfig:
    banks = 1 if serialized_contention else 4
    queue_depth = 1 if serialized_contention else 4
    return ResourceGraphConfig(
        num_cores=1,
        pe_rows=4,
        pe_cols=4,
        cycle_ps=CYCLE_PS,
        pe_issue_queue_depth=4,
        pe_completion_queue_depth=4,
        dtype="int8",
        sram_capacity_bytes=4096,
        sram_num_banks=banks,
        sram_latency_ps=GLOBAL_SRAM_LATENCY_PS,
        sram_bank_queue_depth=queue_depth,
        sram_interleave_bytes=OPERAND_BYTES,
        noc_credits=1 if serialized_contention else 4,
        noc_latency_ps=NOC_RETURN_LATENCY_PS,
        noc_link_bytes_per_cycle=0,
        system_dma_burst_bytes=OPERAND_BYTES,
        system_dma_max_outstanding=4,
        system_dma_queue_depth=4,
        dma_burst_bytes=OPERAND_BYTES,
        dma_max_outstanding=4,
        dma_queue_depth=4,
        local_sram_capacity_bytes=4096,
        local_sram_num_banks=banks,
        local_sram_latency_ps=LOCAL_SRAM_LATENCY_PS,
        local_sram_bank_queue_depth=queue_depth,
        local_sram_interleave_bytes=OPERAND_BYTES,
        rf_num_registers=16,
        rf_register_bits=128,
        rf_read_ports=2,
        rf_write_ports=1,
        rf_max_outstanding=4,
    )


def _classify_token(token: str) -> str | None:
    patterns = (
        ("offchip_read_done", ".offchip_read."),
        ("global_sram_stage_done", ".global_sram_stage."),
        ("local_sram_stage_done", ".local_sram_stage."),
        ("register_file_load_done", ".register_file_load."),
        ("register_file_drain_done", ".register_file_drain."),
        ("local_sram_drain_done", ".local_sram_drain."),
        ("global_sram_drain_done", ".global_sram_drain."),
        ("offchip_write_done", ".offchip_write."),
    )
    for stage, marker in patterns:
        if marker in token:
            return stage
    if token.endswith("golden_gemm.m0.n0.k0.done"):
        return "compute_done"
    return None


def _observed_timestamps(kernel: EventKernel, makespan_ps: int) -> dict[str, int]:
    stages: dict[str, list[int]] = {}
    for token, record in kernel.snapshot()["tokens"].items():
        stage = _classify_token(token)
        produced_at_ps = record["produced_at_ps"]
        if stage is not None and produced_at_ps is not None:
            stages.setdefault(stage, []).append(produced_at_ps)
    observed = {stage: max(times) for stage, times in stages.items()}
    observed["scheduled_makespan"] = makespan_ps
    return observed


def _run_case(name: str, serialized_contention: bool) -> dict[str, Any]:
    config = _resource_config(serialized_contention)
    resource_graph = ResourceGraph(config)
    router = MemoryRouter(
        {
            MemorySpace.LPDDR5: FixedLatencyMemory(
                "golden_lpddr5", LPDDR5_LATENCY_PS, max_outstanding=4
            ),
            MemorySpace.HB_WMEM: FixedLatencyMemory(
                "golden_hb_wmem", HB_WMEM_LATENCY_PS, max_outstanding=4
            ),
        }
    )
    lowering = LoweringConfig(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=16,
        element_bytes=1,
        aggregate_folds=False,
        coarse_gemm=False,
        coarse_vector=False,
        stage_through_sram=True,
    )
    dispatcher = DiTDispatcher(
        (_workload(),),
        lowering,
        CYCLE_PS,
        router,
        resource_graph=resource_graph,
        scheduler=RoundRobinScheduler(1),
        trace_enabled=True,
    )
    accumulator = _RunAccumulator()
    kernel = EventKernel(trace_enabled=True)
    router.register_backends(kernel)
    resource_graph.register(kernel)
    dispatcher._simulate_block(0, 0, 0, accumulator, kernel=kernel)

    expected = _expected_timestamps(serialized_contention)
    observed = _observed_timestamps(kernel, accumulator.now_ps)
    comparisons = {
        stage: {
            "expected_ps": expected_ps,
            "observed_ps": observed.get(stage),
            "absolute_error_ps": (
                None if observed.get(stage) is None else abs(observed[stage] - expected_ps)
            ),
        }
        for stage, expected_ps in expected.items()
    }
    exact = all(
        comparison["absolute_error_ps"] == 0 for comparison in comparisons.values()
    )
    return {
        "case": name,
        "contention": {
            "serialized": serialized_contention,
            "noc_credits": config.noc_credits,
            "global_sram_banks": config.sram_num_banks,
            "local_sram_banks": config.local_sram_num_banks,
        },
        "timestamps": comparisons,
        "exact": exact,
        "trace_digest_sha256": kernel.trace.digest() if kernel.trace is not None else None,
        "trace_record_count": len(kernel.trace.records) if kernel.trace is not None else 0,
        "resource_busy_ps": {
            "offchip_memory": router.busy_ps,
            "pe": resource_graph.cores[0].pe.busy_ps,
            "register_file": resource_graph.cores[0].rf.busy_ps,
        },
    }


def run_validation() -> dict[str, Any]:
    cases = [
        _run_case("parallel_banks", serialized_contention=False),
        _run_case("single_credit_single_bank", serialized_contention=True),
    ]
    return {
        "evidence_status": "independent_max_plus_golden_schedule",
        "scope": (
            "off-chip read -> system DMA -> credit bus -> global SRAM -> local DMA -> "
            "local SRAM -> RF -> PE -> RF -> local SRAM -> global SRAM -> off-chip write"
        ),
        "timing_terms": {
            "service_time": "per-request occupancy from the configured resource model",
            "busy_time": "sum of occupied service intervals for one resource",
            "critical_path": "longest dependency and resource-order path",
            "scheduled_makespan": "last completion timestamp minus first issue timestamp",
            "simulator_wall_clock": "excluded from architectural validation",
        },
        "oracle_contract": {
            "method": "independent max-plus recurrence",
            "operand_bytes": OPERAND_BYTES,
            "gemm_shape": [4, 4, 4],
            "gemm_cycles": {"fill": 3, "body": 4, "drain": 3},
            "units": "ps",
        },
        "cases": cases,
        "all_exact": all(case["exact"] for case in cases),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    payload = run_validation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"all_exact={payload['all_exact']} -> {args.output}")
    return 0 if payload["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
