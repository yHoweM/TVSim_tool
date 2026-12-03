#!/usr/bin/env python3
"""Validate task-level memory events, overlap, contention, and fused residency."""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.router import MemoryRouter


DEFAULT_OUTPUT = (
    ROOT / "model_validation" / "evidence" / "tvsim_core" / "tile_event_memory_validation.json"
)


def _gemm_workload(m: int, n: int, k: int) -> WorkloadIR:
    return WorkloadIR(
        "1.0",
        (
            TensorIR("a", (m, k), "int8"),
            TensorIR("b", (k, n), "int8"),
            TensorIR("c", (m, n), "int8", producer="gemm"),
        ),
        (OpIR("gemm", "gemm", ("a", "b"), ("c",), attrs={"m": m, "n": n, "k": k}),),
        {"dtype": "int8", "block_index": 0},
    )


def _static_weight_gemm_workload(m: int, n: int, k: int) -> WorkloadIR:
    return WorkloadIR(
        "1.0",
        (
            TensorIR("a", (m, k), "int8"),
            TensorIR("c", (m, n), "int8", producer="gemm"),
        ),
        (OpIR("gemm", "gemm", ("a",), ("c",), attrs={"m": m, "n": n, "k": k}),),
        {"dtype": "int8", "block_index": 0},
    )


def _fused_attention_workload(tokens: int = 4, head_dim: int = 4) -> WorkloadIR:
    projected_shape = (tokens, head_dim)
    score_shape = (tokens, tokens)
    return WorkloadIR(
        "1.0",
        (
            TensorIR("q", projected_shape, "int8"),
            TensorIR("k", projected_shape, "int8"),
            TensorIR("scores", score_shape, "int8", producer="qk"),
            TensorIR("probabilities", score_shape, "int8", producer="softmax"),
            TensorIR("value", projected_shape, "int8"),
            TensorIR("output", projected_shape, "int8", producer="pv"),
        ),
        (
            OpIR(
                "qk",
                "gemm",
                ("q", "k"),
                ("scores",),
                attrs={
                    "m": tokens,
                    "n": tokens,
                    "k": head_dim,
                    "batch": 1,
                    "attention_role": "qk",
                },
            ),
            OpIR(
                "softmax",
                "softmax",
                ("scores",),
                ("probabilities",),
                data_deps=("qk",),
                attrs={
                    "rows": tokens,
                    "columns": tokens,
                    "input_count": 1,
                    "attention_role": "softmax",
                },
            ),
            OpIR(
                "pv",
                "gemm",
                ("probabilities", "value"),
                ("output",),
                data_deps=("softmax",),
                attrs={
                    "m": tokens,
                    "n": head_dim,
                    "k": tokens,
                    "batch": 1,
                    "attention_role": "pv",
                },
            ),
        ),
        {"dtype": "int8", "block_index": 0},
    )


def _resource_config(
    *,
    num_cores: int = 1,
    banks: int = 4,
    noc_credits: int = 16,
    dma_outstanding: int = 8,
    noc_link_bytes_per_cycle: int = 0,
    dma_burst_bytes: int = 4,
) -> ResourceGraphConfig:
    return ResourceGraphConfig(
        num_cores=num_cores,
        pe_rows=4,
        pe_cols=4,
        cycle_ps=1_000,
        dtype="int8",
        sram_capacity_bytes=1 << 20,
        sram_num_banks=banks,
        sram_latency_ps=500,
        sram_bank_queue_depth=64,
        sram_interleave_bytes=4,
        local_sram_capacity_bytes=1 << 16,
        local_sram_num_banks=banks,
        local_sram_latency_ps=500,
        local_sram_bank_queue_depth=64,
        local_sram_interleave_bytes=4,
        system_dma_burst_bytes=dma_burst_bytes,
        system_dma_max_outstanding=dma_outstanding,
        system_dma_queue_depth=32,
        dma_burst_bytes=dma_burst_bytes,
        dma_max_outstanding=dma_outstanding,
        dma_queue_depth=32,
        noc_credits=noc_credits,
        noc_latency_ps=10,
        noc_link_bytes_per_cycle=noc_link_bytes_per_cycle,
    )


def _simulate(
    workload: WorkloadIR,
    resource_config: ResourceGraphConfig,
    *,
    buffer_slots: int = 2,
    attention_mode: str = "materialized",
    trace_enabled: bool = False,
    weight_buffer_capacity_bytes: int = 0,
) -> tuple[_RunAccumulator, ResourceGraph, EventKernel]:
    graph = ResourceGraph(resource_config)
    router = MemoryRouter(
        create_memory_backends(fixed_latency_ps=10, max_outstanding=128)
    )
    lowering = LoweringConfig(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=4,
        element_bytes=1,
        aggregate_folds=False,
        coarse_gemm=False,
        coarse_vector=False,
        memory_timing_mode="tile_events",
        tile_buffer_slots=buffer_slots,
        attention_mode=attention_mode,
        cluster_weight_buffer_capacity_bytes=weight_buffer_capacity_bytes,
        cluster_weight_buffer_banks=4,
        cluster_weight_buffer_interleave_bytes=4,
    )
    dispatcher = DiTDispatcher(
        (workload,),
        lowering,
        resource_config.cycle_ps,
        router,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(graph.num_cores),
        trace_enabled=trace_enabled,
    )
    kernel = EventKernel(trace_enabled=trace_enabled)
    router.register_backends(kernel)
    graph.register(kernel)
    if dispatcher._weight_buffer is not None:
        kernel.register(dispatcher._weight_buffer)
    accumulator = _RunAccumulator()
    dispatcher._simulate_block(0, 0, 0, accumulator, kernel=kernel)
    return accumulator, graph, kernel


def _memory_counts(accumulator: _RunAccumulator, graph: ResourceGraph) -> dict[str, int]:
    return {
        "makespan_ps": accumulator.now_ps,
        "global_sram_read_bytes": graph.global_sram.read_bytes,
        "global_sram_write_bytes": graph.global_sram.write_bytes,
        "local_sram_read_bytes": sum(core.local_sram.read_bytes for core in graph.cores),
        "local_sram_write_bytes": sum(core.local_sram.write_bytes for core in graph.cores),
        "rf_read_bytes": sum(core.rf.read_bytes for core in graph.cores),
        "rf_write_bytes": sum(core.rf.write_bytes for core in graph.cores),
        "gemm_macs": accumulator.gemm_macs,
        "vector_elements": accumulator.vector_elements,
    }


def _exact_case(
    name: str,
    workload: WorkloadIR,
    expected: dict[str, int],
) -> dict[str, Any]:
    accumulator, graph, _kernel = _simulate(workload, _resource_config())
    observed = _memory_counts(accumulator, graph)
    comparisons = {
        key: {
            "expected": value,
            "observed": observed[key],
            "exact": observed[key] == value,
        }
        for key, value in expected.items()
    }
    return {
        "case": name,
        "comparisons": comparisons,
        "exact": all(comparison["exact"] for comparison in comparisons.values()),
    }


def _executor_snapshots(kernel: EventKernel) -> dict[str, dict[str, Any]]:
    snapshots = kernel.snapshot()["components"]
    return {
        snapshot["operator"].split(".")[-1]: snapshot
        for snapshot in snapshots.values()
        if isinstance(snapshot, dict) and "buffer_bindings" in snapshot
    }


def _residency_snapshot(kernel: EventKernel) -> dict[str, Any]:
    return next(
        snapshot
        for name, snapshot in kernel.snapshot()["components"].items()
        if name.startswith("streaming_residency")
    )


def run_validation() -> dict[str, Any]:
    exact_cases = [
        _exact_case(
            "one_gemm_tile",
            _gemm_workload(4, 4, 4),
            {
                "global_sram_read_bytes": 48,
                "global_sram_write_bytes": 48,
                "local_sram_read_bytes": 48,
                "local_sram_write_bytes": 48,
                "rf_read_bytes": 16,
                "rf_write_bytes": 32,
                "gemm_macs": 64,
            },
        ),
        _exact_case(
            "two_k_folds",
            _gemm_workload(4, 4, 8),
            {
                "global_sram_read_bytes": 80,
                "global_sram_write_bytes": 80,
                "local_sram_read_bytes": 96,
                "local_sram_write_bytes": 96,
                "rf_read_bytes": 32,
                "rf_write_bytes": 80,
                "gemm_macs": 128,
            },
        ),
    ]

    workload = _gemm_workload(8, 8, 8)
    one_slot, _, _ = _simulate(workload, _resource_config(), buffer_slots=1)
    two_slots, _, _ = _simulate(workload, _resource_config(), buffer_slots=2)
    overlap = {
        "one_buffer_slot_ps": one_slot.now_ps,
        "two_buffer_slots_ps": two_slots.now_ps,
        "overlap_reduces_makespan": two_slots.now_ps < one_slot.now_ps,
    }

    reuse_accumulator, _, reuse_kernel = _simulate(
        _gemm_workload(8, 8, 4),
        _resource_config(),
        trace_enabled=True,
    )
    reuse_pool = _residency_snapshot(reuse_kernel)["pools"]["global_sram"]
    if reuse_kernel.trace is None:
        raise RuntimeError("streaming validation requires an event trace")
    first_compute_ps = min(
        record.time_ps for record in reuse_kernel.trace.records if record.kind == "tile_issue"
    )
    last_fetch_ps = max(
        record.time_ps
        for record in reuse_kernel.trace.records
        if record.target.startswith("streaming_residency")
        and record.kind == "offchip_done"
    )
    first_output_write_ps = min(
        record.time_ps
        for record in reuse_kernel.trace.records
        if record.kind == "write_offchip_result"
    )
    last_compute_ps = max(
        record.time_ps for record in reuse_kernel.trace.records if record.kind == "tile_issue"
    )
    constrained_accumulator, _, constrained_kernel = _simulate(
        _gemm_workload(8, 8, 4),
        replace(_resource_config(), sram_capacity_bytes=32),
    )
    constrained_pool = _residency_snapshot(constrained_kernel)["pools"]["global_sram"]
    streaming_residency = {
        "semantic_input_bytes": 64,
        "reuse_case_offchip_read_bytes": reuse_accumulator.memory_bytes_by_space[
            "LPDDR5"
        ]["read"],
        "reuse_case_hits": reuse_pool["hits"],
        "reuse_case_misses": reuse_pool["misses"],
        "reuse_case_load_misses": reuse_pool["load_misses"],
        "reuse_case_output_reservations": reuse_pool["reserve_misses"],
        "reuse_case_evictions": reuse_pool["evictions"],
        "first_compute_ps": first_compute_ps,
        "last_region_fetch_ps": last_fetch_ps,
        "offchip_compute_overlap": first_compute_ps < last_fetch_ps,
        "first_output_write_ps": first_output_write_ps,
        "last_compute_ps": last_compute_ps,
        "output_compute_overlap": first_output_write_ps < last_compute_ps,
        "constrained_capacity_bytes": constrained_pool["capacity_bytes"],
        "constrained_peak_resident_bytes": constrained_pool["peak_resident_bytes"],
        "constrained_capacity_stalls": constrained_pool["capacity_stalls"],
        "constrained_evictions": constrained_pool["evictions"],
        "constrained_offchip_read_bytes": constrained_accumulator.memory_bytes_by_space[
            "LPDDR5"
        ]["read"],
        "all_physical_addresses_in_bounds": (
            reuse_pool["all_regions_in_bounds"]
            and constrained_pool["all_regions_in_bounds"]
        ),
    }
    streaming_residency["all_checks_pass"] = (
        streaming_residency["reuse_case_offchip_read_bytes"]
        == streaming_residency["semantic_input_bytes"]
        and streaming_residency["reuse_case_hits"] > 0
        and streaming_residency["reuse_case_evictions"] == 0
        and streaming_residency["offchip_compute_overlap"]
        and streaming_residency["output_compute_overlap"]
        and streaming_residency["constrained_peak_resident_bytes"]
        <= streaming_residency["constrained_capacity_bytes"]
        and streaming_residency["constrained_capacity_stalls"] > 0
        and streaming_residency["constrained_evictions"] > 0
        and streaming_residency["constrained_offchip_read_bytes"]
        > streaming_residency["semantic_input_bytes"]
        and streaming_residency["all_physical_addresses_in_bounds"]
    )

    weight_accumulator, _, weight_kernel = _simulate(
        _static_weight_gemm_workload(8, 8, 4),
        _resource_config(),
        weight_buffer_capacity_bytes=16,
    )
    weight_components = weight_kernel.snapshot()["components"]
    weight_pool = _residency_snapshot(weight_kernel)["pools"]["weight_buffer"]
    weight_buffer_refill = {
        "semantic_weight_bytes": 32,
        "offchip_weight_read_bytes": weight_accumulator.memory_bytes_by_space[
            "HB-WMEM"
        ]["read"],
        "capacity_bytes": weight_pool["capacity_bytes"],
        "peak_resident_bytes": weight_pool["peak_resident_bytes"],
        "capacity_stalls": weight_pool["capacity_stalls"],
        "evictions": weight_pool["evictions"],
        "all_physical_addresses_in_bounds": weight_pool["all_regions_in_bounds"],
        "physical_sram_out_of_bounds_requests": weight_components[
            "cluster_weight_buffer"
        ]["capacity_retry_count"],
    }
    weight_buffer_refill["all_checks_pass"] = (
        weight_buffer_refill["offchip_weight_read_bytes"]
        > weight_buffer_refill["semantic_weight_bytes"]
        and weight_buffer_refill["peak_resident_bytes"]
        <= weight_buffer_refill["capacity_bytes"]
        and weight_buffer_refill["capacity_stalls"] > 0
        and weight_buffer_refill["evictions"] > 0
        and weight_buffer_refill["all_physical_addresses_in_bounds"]
        and weight_buffer_refill["physical_sram_out_of_bounds_requests"] == 0
    )

    contention_configs = {
        "relaxed": _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=64,
            dma_outstanding=16,
            dma_burst_bytes=2,
        ),
        "one_sram_bank": _resource_config(
            num_cores=2,
            banks=1,
            noc_credits=64,
            dma_outstanding=16,
            dma_burst_bytes=2,
        ),
        "one_noc_credit": _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=1,
            dma_outstanding=16,
            dma_burst_bytes=2,
        ),
        "one_dma_outstanding": _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=64,
            dma_outstanding=1,
            dma_burst_bytes=2,
        ),
        "sixteen_byte_noc_link": _resource_config(
            num_cores=2,
            banks=8,
            noc_credits=64,
            dma_outstanding=16,
            noc_link_bytes_per_cycle=16,
            dma_burst_bytes=2,
        ),
    }
    contention_makespans = {
        name: _simulate(workload, config)[0].now_ps
        for name, config in contention_configs.items()
    }
    relaxed_ps = contention_makespans["relaxed"]
    contention = {
        "makespan_ps": contention_makespans,
        "all_constraints_increase_makespan": all(
            makespan > relaxed_ps
            for name, makespan in contention_makespans.items()
            if name != "relaxed"
        ),
    }

    fused_accumulator, fused_graph, fused_kernel = _simulate(
        _fused_attention_workload(),
        _resource_config(),
        attention_mode="fused_tiled",
        trace_enabled=True,
    )
    executors = _executor_snapshots(fused_kernel)
    attention = executors["pv"]
    bindings = attention["buffer_bindings"]
    pe_phases = [
        phase
        for core in fused_graph.cores
        for phase in core.pe.snapshot()["phase_records"]
    ]
    vector_issues = [
        record
        for core in fused_graph.cores
        for record in core.vector.issue_records
        if ".softmax." in record.instruction_id
    ]
    qk_issue_ps = min(
        phase["start_ps"]
        for phase in pe_phases
        if phase["phase"] == "fill" and ".qk." in phase["tile_id"]
    )
    qk_complete_ps = max(
        phase["end_ps"] for phase in pe_phases if ".qk." in phase["tile_id"]
    )
    softmax_issue_ps = [record.issue_ps for record in vector_issues]
    softmax_complete_ps = [record.complete_ps for record in vector_issues]
    pv_issue_ps = min(
        phase["start_ps"]
        for phase in pe_phases
        if phase["phase"] == "fill" and ".pv.n" in phase["tile_id"]
    )
    fused_residency = {
        "offchip_read_bytes": fused_accumulator.memory_bytes_by_space["LPDDR5"]["read"],
        "offchip_write_bytes": fused_accumulator.memory_bytes_by_space["LPDDR5"]["write"],
        "expected_offchip_read_bytes": 48,
        "expected_offchip_write_bytes": 16,
        "external_buffers": sorted(bindings),
        "expected_external_buffers": ["K", "O", "Q", "V"],
        "gemm_macs": fused_accumulator.gemm_macs,
        "expected_gemm_macs": 128,
        "vector_elements": fused_accumulator.vector_elements,
        "local_result_peak_bytes": attention["local_result_pool"]["peak_bytes"],
        "local_result_capacity_stalls": attention["local_result_pool"]["capacity_stalls"],
        "live_local_results_after_completion": attention["local_result_pool"]["live_allocations"],
        "qk_issue_ps": qk_issue_ps,
        "qk_complete_ps": qk_complete_ps,
        "softmax_issue_ps": softmax_issue_ps,
        "softmax_complete_ps": softmax_complete_ps,
        "pv_issue_ps": pv_issue_ps,
    }
    fused_residency["no_materialized_attention_matrix"] = (
        fused_residency["external_buffers"]
        == fused_residency["expected_external_buffers"]
    )
    fused_residency["block_dependency_order_exact"] = (
        qk_complete_ps <= min(softmax_issue_ps)
        and softmax_issue_ps == sorted(softmax_issue_ps)
        and max(softmax_complete_ps) <= pv_issue_ps
    )
    fused_residency["compute_conservation_exact"] = (
        fused_residency["gemm_macs"]
        == fused_residency["expected_gemm_macs"]
    )
    fused_residency["offchip_traffic_exact"] = (
        fused_residency["offchip_read_bytes"]
        == fused_residency["expected_offchip_read_bytes"]
        and fused_residency["offchip_write_bytes"]
        == fused_residency["expected_offchip_write_bytes"]
    )

    blockwise_ample, _, blockwise_ample_kernel = _simulate(
        _fused_attention_workload(tokens=8),
        _resource_config(),
        attention_mode="fused_tiled",
    )
    blockwise_constrained, _, blockwise_constrained_kernel = _simulate(
        _fused_attention_workload(tokens=8),
        replace(_resource_config(), sram_capacity_bytes=64),
        attention_mode="fused_tiled",
    )
    ample_pool = _residency_snapshot(blockwise_ample_kernel)["pools"]["global_sram"]
    constrained_attention_pool = _residency_snapshot(blockwise_constrained_kernel)[
        "pools"
    ]["global_sram"]
    blockwise_capacity = {
        "query_tokens": 8,
        "head_dim": 4,
        "q_block_size": 4,
        "kv_block_size": 4,
        "expected_gemm_macs": 512,
        "ample_capacity_bytes": ample_pool["capacity_bytes"],
        "ample_offchip_read_bytes": blockwise_ample.memory_bytes_by_space[
            "LPDDR5"
        ]["read"],
        "ample_offchip_write_bytes": blockwise_ample.memory_bytes_by_space[
            "LPDDR5"
        ]["write"],
        "ample_evictions": ample_pool["evictions"],
        "constrained_capacity_bytes": constrained_attention_pool["capacity_bytes"],
        "constrained_peak_resident_bytes": constrained_attention_pool[
            "peak_resident_bytes"
        ],
        "constrained_offchip_read_bytes": blockwise_constrained.memory_bytes_by_space[
            "LPDDR5"
        ]["read"],
        "constrained_offchip_write_bytes": blockwise_constrained.memory_bytes_by_space[
            "LPDDR5"
        ]["write"],
        "constrained_evictions": constrained_attention_pool["evictions"],
        "all_physical_addresses_in_bounds": constrained_attention_pool[
            "all_regions_in_bounds"
        ],
        "observed_gemm_macs": blockwise_constrained.gemm_macs,
        "observed_vector_elements": blockwise_constrained.vector_elements,
        "expected_vector_elements": 384,
    }
    blockwise_capacity["all_checks_pass"] = (
        blockwise_capacity["ample_offchip_read_bytes"] == 96
        and blockwise_capacity["ample_offchip_write_bytes"] == 32
        and blockwise_capacity["ample_evictions"] == 0
        and blockwise_capacity["constrained_peak_resident_bytes"] <= 64
        and blockwise_capacity["constrained_offchip_read_bytes"] > 96
        and blockwise_capacity["constrained_offchip_write_bytes"] == 32
        and blockwise_capacity["constrained_evictions"] > 0
        and blockwise_capacity["all_physical_addresses_in_bounds"]
        and blockwise_capacity["observed_gemm_macs"]
        == blockwise_capacity["expected_gemm_macs"]
        and blockwise_capacity["observed_vector_elements"]
        == blockwise_capacity["expected_vector_elements"]
    )

    all_checks_pass = (
        all(case["exact"] for case in exact_cases)
        and overlap["overlap_reduces_makespan"]
        and contention["all_constraints_increase_makespan"]
        and fused_residency["no_materialized_attention_matrix"]
        and fused_residency["block_dependency_order_exact"]
        and fused_residency["compute_conservation_exact"]
        and fused_residency["local_result_peak_bytes"] > 0
        and fused_residency["live_local_results_after_completion"] == 0
        and fused_residency["offchip_traffic_exact"]
        and blockwise_capacity["all_checks_pass"]
        and streaming_residency["all_checks_pass"]
        and weight_buffer_refill["all_checks_pass"]
    )
    return {
        "evidence_status": "tile_event_hardware_path_validation",
        "timing_mode": "tile_events",
        "event_path": [
            "offchip",
            "global_sram_dma",
            "noc",
            "global_sram",
            "local_dma",
            "local_sram",
            "register_file",
            "compute",
            "register_file",
            "local_sram",
            "global_sram_dma",
            "offchip",
        ],
        "exact_byte_cases": exact_cases,
        "double_buffer_overlap": overlap,
        "streaming_residency": streaming_residency,
        "weight_buffer_refill": weight_buffer_refill,
        "contention_sensitivity": contention,
        "fused_attention_residency": fused_residency,
        "blockwise_attention_capacity": blockwise_capacity,
        "all_checks_pass": all_checks_pass,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    payload = run_validation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"all_checks_pass={payload['all_checks_pass']} -> {args.output}")
    return 0 if payload["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
