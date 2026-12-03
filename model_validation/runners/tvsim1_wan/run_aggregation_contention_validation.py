#!/usr/bin/env python3
"""Bound production aggregation/coarse-lowering error under contention.

The 64-byte run is a fine-granularity simulator reference, not silicon ground
truth.  Every pressure profile is evaluated with identical workload and
hardware parameters across five DMA burst sizes and two lowering modes.  The
output separates transaction aggregation error, coarse-lowering error, and
their combined production-path error.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import DiTDispatcher, _RunAccumulator
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.engine.stalls import StallTracker
from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR
from tvsim_core.inputs import load_hardware_config
from tvsim_core.lowering.dit_block import LoweringConfig
from tvsim_core.memory.fixed_latency import FixedLatencyMemory
from tvsim_core.memory.interface import MemorySpace
from tvsim_core.memory.router import MemoryRouter


BURST_BYTES = (64, 4 * 1024, 64 * 1024, 1024 * 1024, 64 * 1024 * 1024)
REFERENCE_BURST_BYTES = 64
PRODUCTION_BURST_BYTES = 64 * 1024 * 1024
DEFAULT_OUTPUT = (
    ROOT
    / "model_validation"
    / "evidence"
    / "tvsim_core"
    / "aggregation_contention_validation.json"
)


def _workload() -> WorkloadIR:
    elements = 512 * 512
    return WorkloadIR(
        schema_version="1.0",
        tensors=(
            TensorIR("activation", (512, 512), "int8"),
            TensorIR("gemm_output", (512, 512), "int8", producer="contention_gemm"),
            TensorIR("vector_output", (512, 512), "int8", producer="contention_vector"),
        ),
        ops=(
            OpIR(
                op_id="contention_gemm",
                kind="gemm",
                inputs=("activation",),
                outputs=("gemm_output",),
                attrs={"m": 512, "n": 512, "k": 512},
            ),
            OpIR(
                op_id="contention_vector",
                kind="vector",
                inputs=("gemm_output",),
                outputs=("vector_output",),
                data_deps=("contention_gemm",),
                attrs={"elements": elements, "operation": "vadd"},
            ),
        ),
        metadata={"dtype": "int8", "block_index": 0},
    )


def _base_config() -> ResourceGraphConfig:
    return ResourceGraphConfig(
        num_cores=4,
        pe_rows=64,
        pe_cols=64,
        cycle_ps=1_000,
        pe_issue_queue_depth=4,
        pe_completion_queue_depth=4,
        vector_queue_depth=16,
        dtype="int8",
        sram_capacity_bytes=16 * 1024 * 1024,
        sram_num_banks=64,
        sram_latency_ps=5_000,
        sram_bank_queue_depth=5_000,
        sram_interleave_bytes=64,
        noc_credits=10_000,
        noc_latency_ps=100,
        system_dma_burst_bytes=REFERENCE_BURST_BYTES,
        system_dma_max_outstanding=5_000,
        system_dma_queue_depth=16,
        dma_burst_bytes=REFERENCE_BURST_BYTES,
        dma_max_outstanding=5_000,
        dma_queue_depth=16,
        local_sram_capacity_bytes=2 * 1024 * 1024,
        local_sram_num_banks=16,
        local_sram_latency_ps=3_000,
        local_sram_bank_queue_depth=5_000,
        local_sram_interleave_bytes=64,
        rf_num_registers=64,
        rf_register_bits=2048,
        rf_max_outstanding=16,
    )


def _pressure_config(name: str, burst_bytes: int) -> ResourceGraphConfig:
    if name == "modeled_asic_3d":
        return ResourceGraphConfig.from_hardware_config(
            load_hardware_config("modeled_asic_3d"),
            dtype="int8",
            dma_burst_bytes=burst_bytes,
        )
    config = replace(
        _base_config(),
        system_dma_burst_bytes=burst_bytes,
        dma_burst_bytes=burst_bytes,
    )
    if name == "no_contention":
        return config
    if name == "shared_bus_credit_limited":
        return replace(config, noc_credits=1)
    if name == "sram_bank_limited":
        return replace(
            config,
            sram_num_banks=1,
            sram_bank_queue_depth=1,
            local_sram_num_banks=1,
            local_sram_bank_queue_depth=1,
        )
    if name == "dma_outstanding_limited":
        return replace(
            config,
            system_dma_max_outstanding=1,
            system_dma_queue_depth=1,
            dma_max_outstanding=1,
            dma_queue_depth=1,
        )
    raise ValueError(f"unknown pressure profile: {name}")


def _run_one(pressure: str, burst_bytes: int, coarse: bool) -> dict[str, Any]:
    resource_config = _pressure_config(pressure, burst_bytes)
    resource_graph = ResourceGraph(resource_config)
    stalls = StallTracker()
    for channel in resource_graph.system_dma_channels:
        channel.stall_tracker = stalls
    for core in resource_graph.cores:
        core.local_dma.stall_tracker = stalls

    router = MemoryRouter(
        {
            MemorySpace.LPDDR5: FixedLatencyMemory("contention_lpddr5", 100, 32),
            MemorySpace.HB_WMEM: FixedLatencyMemory("contention_hb_wmem", 80, 32),
        }
    )
    lowering = LoweringConfig(
        tile_m=64,
        tile_n=64,
        tile_k=64,
        vector_chunk=4096,
        element_bytes=1,
        aggregate_folds=coarse,
        coarse_gemm=coarse,
        coarse_vector=coarse,
        coarse_partitions=resource_graph.num_cores,
        stage_through_sram=True,
    )
    dispatcher = DiTDispatcher(
        (_workload(),),
        lowering,
        resource_config.cycle_ps,
        router,
        resource_graph=resource_graph,
        scheduler=RoundRobinScheduler(resource_graph.num_cores),
        trace_enabled=False,
    )
    accumulator = _RunAccumulator()
    kernel = EventKernel(trace_enabled=False)
    router.register_backends(kernel)
    resource_graph.register(kernel)
    started = time.perf_counter()
    dispatcher._simulate_block(0, 0, 0, accumulator, kernel=kernel)
    wall_s = time.perf_counter() - started
    result = dispatcher._build_result(accumulator, {"W": 1, "H": 0, "M": 0}, ())

    operator_durations = {
        op_id.split("s0.b0.", 1)[-1]: end_ps - start_ps
        for op_id, (start_ps, end_ps) in result.operator_timing.items()
    }
    return {
        "pressure": pressure,
        "burst_bytes": burst_bytes,
        "lowering": (
            "partitioned_coarse_operator_memory"
            if coarse
            else "tile_compute_operator_memory"
        ),
        "makespan_ps": result.makespan_ps,
        "busy_ps_by_resource": result.busy_ps_by_resource,
        "operator_duration_ps": operator_durations,
        "gemm_macs": result.gemm_macs,
        "vector_elements": result.vector_elements,
        "memory_bytes": result.memory_bytes,
        "memory_bytes_by_space": result.memory_bytes_by_space,
        "stall_counts": stalls.snapshot(),
        "pe_issue_stalls": sum(core.pe.pe.issue_stalls for core in resource_graph.cores),
        "vector_stalls": {
            "queue": sum(core.vector.queue_stalls for core in resource_graph.cores),
            "scoreboard": sum(core.vector.scoreboard_stalls for core in resource_graph.cores),
            "initiation_interval": sum(core.vector.ii_stalls for core in resource_graph.cores),
        },
        "wall_s": wall_s,
        "resource_contract": {
            "cores": resource_graph.num_cores,
            "noc_credits": resource_config.noc_credits,
            "global_sram_banks": resource_config.sram_num_banks,
            "local_sram_banks": resource_config.local_sram_num_banks,
            "system_dma_max_outstanding": resource_config.system_dma_max_outstanding,
            "local_dma_max_outstanding": resource_config.dma_max_outstanding,
        },
    }


def _relative_error(value: int | float, reference: int | float) -> float:
    if reference == 0:
        return 0.0 if value == 0 else float("inf")
    return abs(value - reference) / abs(reference)


def _metric_errors(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    busy_keys = sorted(set(candidate["busy_ps_by_resource"]) | set(reference["busy_ps_by_resource"]))
    operator_keys = sorted(
        set(candidate["operator_duration_ps"]) | set(reference["operator_duration_ps"])
    )
    return {
        "makespan_relative_error": _relative_error(
            candidate["makespan_ps"], reference["makespan_ps"]
        ),
        "busy_time_relative_error": {
            key: _relative_error(
                candidate["busy_ps_by_resource"].get(key, 0),
                reference["busy_ps_by_resource"].get(key, 0),
            )
            for key in busy_keys
        },
        "operator_duration_relative_error": {
            key: _relative_error(
                candidate["operator_duration_ps"].get(key, 0),
                reference["operator_duration_ps"].get(key, 0),
            )
            for key in operator_keys
        },
        "invariants": {
            "gemm_macs_equal": candidate["gemm_macs"] == reference["gemm_macs"],
            "vector_elements_equal": (
                candidate["vector_elements"] == reference["vector_elements"]
            ),
            "memory_bytes_equal": candidate["memory_bytes"] == reference["memory_bytes"],
            "memory_space_bytes_equal": (
                candidate["memory_bytes_by_space"] == reference["memory_bytes_by_space"]
            ),
        },
    }


def _summarize_profile(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_key = {(run["burst_bytes"], run["lowering"]): run for run in runs}
    physical_reference = by_key[(REFERENCE_BURST_BYTES, "tile_compute_operator_memory")]
    aggregation = []
    coarse = []
    for burst_bytes in BURST_BYTES:
        detailed = by_key[(burst_bytes, "tile_compute_operator_memory")]
        coarse_run = by_key[(burst_bytes, "partitioned_coarse_operator_memory")]
        aggregation.append(
            {
                "burst_bytes": burst_bytes,
                **_metric_errors(detailed, physical_reference),
            }
        )
        coarse.append(
            {
                "burst_bytes": burst_bytes,
                **_metric_errors(coarse_run, detailed),
            }
        )
    production = by_key[(PRODUCTION_BURST_BYTES, "partitioned_coarse_operator_memory")]
    return {
        "transaction_aggregation_vs_64b_tile_compute": aggregation,
        "coarse_compute_vs_same_burst_tile_compute": coarse,
        "production_combined_vs_64b_tile_compute": _metric_errors(
            production, physical_reference
        ),
    }


def run_validation() -> dict[str, Any]:
    pressures = (
        "no_contention",
        "modeled_asic_3d",
        "shared_bus_credit_limited",
        "sram_bank_limited",
        "dma_outstanding_limited",
    )
    profiles: dict[str, Any] = {}
    all_invariants = True
    for pressure in pressures:
        print(f"[{pressure}]", flush=True)
        runs = []
        for burst_bytes in BURST_BYTES:
            for coarse in (False, True):
                run = _run_one(pressure, burst_bytes, coarse)
                runs.append(run)
                print(
                    f"  burst={burst_bytes:>8} lowering={run['lowering']:<17} "
                    f"makespan={run['makespan_ps']}ps wall={run['wall_s']:.2f}s",
                    flush=True,
                )
        comparisons = _summarize_profile(runs)
        for family in (
            comparisons["transaction_aggregation_vs_64b_tile_compute"],
            comparisons["coarse_compute_vs_same_burst_tile_compute"],
        ):
            all_invariants &= all(all(item["invariants"].values()) for item in family)
        all_invariants &= all(
            comparisons["production_combined_vs_64b_tile_compute"]["invariants"].values()
        )
        profiles[pressure] = {"runs": runs, "comparisons": comparisons}

    production_errors = [
        profile["comparisons"]["production_combined_vs_64b_tile_compute"][
            "makespan_relative_error"
        ]
        for profile in profiles.values()
    ]
    return {
        "evidence_status": "operator_memory_envelope_approximation_error_not_silicon_validation",
        "reference": {
            "burst_bytes": REFERENCE_BURST_BYTES,
            "lowering": "tile_compute_operator_memory",
            "qualification": "64-byte transaction reference within the operator-memory envelope",
        },
        "production_path": {
            "burst_bytes": PRODUCTION_BURST_BYTES,
            "lowering": "partitioned_coarse_compute_with_operator_memory_envelope",
        },
        "workload": {
            "gemm_shape": [512, 512, 512],
            "vector_elements": 512 * 512,
            "core_count": "profile_specific",
        },
        "modeling_limit": {
            "operator_memory_transfers": "scheduled as stage barriers around each operator",
            "tile_local_sram_rf_accesses": "counted for energy but not scheduled as timing events",
            "compute_memory_overlap": False,
            "claim_excluded": "tile-level memory-contention equivalence",
        },
        "profiles": profiles,
        "summary": {
            "production_makespan_relative_error_min": min(production_errors),
            "production_makespan_relative_error_max": max(production_errors),
            "all_traffic_and_work_invariants": all_invariants,
            "threshold_status": "measurement_only_no_acceptance_threshold_predeclared",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    payload = run_validation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"production error range="
        f"{payload['summary']['production_makespan_relative_error_min']:.3%}--"
        f"{payload['summary']['production_makespan_relative_error_max']:.3%} "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
