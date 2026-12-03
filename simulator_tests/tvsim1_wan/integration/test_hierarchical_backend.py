"""Equivalence tests for HierarchicalEventBackend vs EventDrivenPEBackend."""

from __future__ import annotations

from typing import Any

import pytest

from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.ir_generator.wan import WanConfig, build_wan_block, calculate_block_stats


def _tiny_wan_config() -> WanConfig:
    return WanConfig(
        model_name="Wan-tiny-hier-test",
        visual_tokens=8,
        hidden=32,
        heads=4,
        head_dim=8,
        ffn_hidden=64,
        blocks=1,
        text_len=4,
        text_dim=16,
        cfg_branches=1,
        dtype="bf16",
    )


def _tiny_execution(**kwargs: Any) -> WanExecutionConfig:
    defaults = dict(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=8,
        cycle_ps=1_000,
        memory_latency_ps=1_000,
        max_outstanding=128,
        schedule_pattern="WHM",
        warmup_steps=1,
        fn_blocks=1,
    )
    defaults.update(kwargs)
    return WanExecutionConfig(**defaults)


# ─── MAC / byte / state invariants ───────────────────────────────────────────


@pytest.mark.parametrize("pe_backend", ["event_driven", "hierarchical"])
def test_hierarchical_preserves_macs_bytes_states(pe_backend: str) -> None:
    config = _tiny_wan_config()
    execution = _tiny_execution(pe_backend=pe_backend)
    dispatcher = WanDispatcher(config, execution)
    result = dispatcher.run()

    stats = calculate_block_stats(build_wan_block(config))
    assert result.gemm_macs == 3 * stats.total_macs
    assert result.executed_blocks_by_state == {"W": 1, "H": 1, "M": 1}
    assert result.memory_bytes > 0
    assert result.makespan_ps > 0


def test_hierarchical_matches_event_driven_accounting() -> None:
    config = _tiny_wan_config()
    execution_ed = _tiny_execution(pe_backend="event_driven")
    execution_hi = _tiny_execution(pe_backend="hierarchical")

    result_ed = WanDispatcher(config, execution_ed).run()
    result_hi = WanDispatcher(config, execution_hi).run()

    assert result_hi.gemm_macs == result_ed.gemm_macs
    assert result_hi.memory_bytes == result_ed.memory_bytes
    assert result_hi.gemm_memory_bytes == result_ed.gemm_memory_bytes
    assert result_hi.vector_memory_bytes == result_ed.vector_memory_bytes
    assert result_hi.vector_elements == result_ed.vector_elements
    assert result_hi.executed_blocks_by_state == result_ed.executed_blocks_by_state


# ─── No-contention makespan ──────────────────────────────────────────────────


def test_hierarchical_no_contention_makespan_matches() -> None:
    """With fixed-latency memory and no contention, makespan must be exact."""
    config = _tiny_wan_config()
    execution_ed = _tiny_execution(pe_backend="event_driven")
    execution_hi = _tiny_execution(pe_backend="hierarchical")

    result_ed = WanDispatcher(config, execution_ed).run()
    result_hi = WanDispatcher(config, execution_hi).run()

    assert result_hi.makespan_ps == result_ed.makespan_ps, (
        f"makespan mismatch: event_driven={result_ed.makespan_ps}, "
        f"hierarchical={result_hi.makespan_ps}"
    )


# ─── Busy_ps ─────────────────────────────────────────────────────────────────


def test_hierarchical_busy_ps_matches_event_driven() -> None:
    config = _tiny_wan_config()
    execution_ed = _tiny_execution(pe_backend="event_driven")
    execution_hi = _tiny_execution(pe_backend="hierarchical")

    result_ed = WanDispatcher(config, execution_ed).run()
    result_hi = WanDispatcher(config, execution_hi).run()

    assert result_hi.busy_ps_by_resource["pe_array"] == result_ed.busy_ps_by_resource["pe_array"], (
        f"PE busy_ps mismatch: event_driven={result_ed.busy_ps_by_resource['pe_array']}, "
        f"hierarchical={result_hi.busy_ps_by_resource['pe_array']}"
    )


# ─── Operator timing ─────────────────────────────────────────────────────────


def test_hierarchical_operator_timing_windows_match() -> None:
    """Operator (start, end) windows must match exactly."""
    config = _tiny_wan_config()
    execution_ed = _tiny_execution(pe_backend="event_driven")
    execution_hi = _tiny_execution(pe_backend="hierarchical")

    result_ed = WanDispatcher(config, execution_ed).run()
    result_hi = WanDispatcher(config, execution_hi).run()

    timing_ed = result_ed.operator_timing
    timing_hi = result_hi.operator_timing

    assert set(timing_ed.keys()) == set(timing_hi.keys()), (
        f"operator keys differ: ed={set(timing_ed.keys())}, hi={set(timing_hi.keys())}"
    )

    for op_id in timing_ed:
        start_ed, end_ed = timing_ed[op_id]
        start_hi, end_hi = timing_hi[op_id]
        assert start_hi == start_ed, (
            f"operator {op_id} start mismatch: ed={start_ed}, hi={start_hi}"
        )
        assert end_hi == end_ed, (
            f"operator {op_id} end mismatch: ed={end_ed}, hi={end_hi}"
        )


# ─── Tile-level (non-coarse) equivalence ────────────────────────────────────


def test_hierarchical_tile_level_makespan_matches() -> None:
    """With coarse_gemm=False and aggregate_folds=False, makespan must match."""
    config = _tiny_wan_config()
    execution_ed = _tiny_execution(
        pe_backend="event_driven", coarse_gemm=False, aggregate_folds=False
    )
    execution_hi = _tiny_execution(
        pe_backend="hierarchical", coarse_gemm=False, aggregate_folds=False
    )

    result_ed = WanDispatcher(config, execution_ed).run()
    result_hi = WanDispatcher(config, execution_hi).run()

    assert result_hi.gemm_macs == result_ed.gemm_macs
    assert result_hi.makespan_ps == result_ed.makespan_ps, (
        f"tile-level makespan mismatch: ed={result_ed.makespan_ps}, "
        f"hi={result_hi.makespan_ps}"
    )
    assert result_hi.busy_ps_by_resource["pe_array"] == result_ed.busy_ps_by_resource["pe_array"]


# ─── Larger workload ─────────────────────────────────────────────────────────


def test_hierarchical_medium_workload_equivalence() -> None:
    """Medium-scale workload (multiple heads, more tokens) must match."""
    config = WanConfig(
        model_name="Wan-medium-hier-test",
        visual_tokens=32,
        hidden=64,
        heads=4,
        head_dim=16,
        ffn_hidden=128,
        blocks=1,
        text_len=8,
        text_dim=32,
        cfg_branches=1,
        dtype="bf16",
    )
    execution_ed = _tiny_execution(
        pe_backend="event_driven", coarse_gemm=False, aggregate_folds=False
    )
    execution_hi = _tiny_execution(
        pe_backend="hierarchical", coarse_gemm=False, aggregate_folds=False
    )

    result_ed = WanDispatcher(config, execution_ed).run()
    result_hi = WanDispatcher(config, execution_hi).run()

    assert result_hi.gemm_macs == result_ed.gemm_macs
    assert result_hi.makespan_ps == result_ed.makespan_ps, (
        f"medium makespan mismatch: ed={result_ed.makespan_ps}, hi={result_hi.makespan_ps}"
    )
    assert result_hi.busy_ps_by_resource["pe_array"] == result_ed.busy_ps_by_resource["pe_array"]


def test_production_projection_contract_rejects_hierarchical_tile_events() -> None:
    """The scalable backend must not be mislabeled as production full-event."""
    from model_validation.runners.tvsim1_wan.run_2d_3d_case_study import run_case

    with pytest.raises(ValueError, match="operator_envelope"):
        run_case(
            "1.3b",
            "2d",
            pe_backend="hierarchical",
            memory_timing_mode="tile_events",
            coarse_gemm=False,
            coarse_vector=False,
            aggregate_folds=False,
        )


# ─── Performance ─────────────────────────────────────────────────────────────


def test_production_1_3b_multicore_block_completes_under_60s() -> None:
    """The 1.3B production-scale multicore block must complete in at most 60 s.

    Uses the default coarse lowering (coarse_gemm=True, aggregate_folds=True)
    Coarse lowering bounds the number of PE events, while the 64 MiB simulation
    aggregation chunk bounds DMA events without changing transferred bytes.
    """
    import time
    from dataclasses import replace
    from pathlib import Path

    from tvsim_core.ir_generator.wan import load_wan
    from tvsim_core.inputs import load_hardware_config
    from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
    from tvsim_core.dispatch.scheduler import RoundRobinScheduler

    ROOT = Path(__file__).parents[3]
    config = replace(load_wan("wan21_1_3b_480p"), blocks=1)
    hardware = load_hardware_config("modeled_asic_3d")
    execution = WanExecutionConfig(
        pe_backend="event_driven",
        attention_mode="fused_tiled",
        coarse_gemm=True,
        aggregate_folds=True,
        tile_m=64,
        tile_n=64,
        tile_k=64,
        memory_latency_ps=100_000,
        max_outstanding=128,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
    )
    resource_graph = ResourceGraph(
        ResourceGraphConfig.from_hardware_config(
            hardware,
            dtype="int8",
            dma_burst_bytes=64 * 1024 * 1024,
        )
    )
    dispatcher = WanDispatcher(
        config,
        execution,
        trace_enabled=False,
        resource_graph=resource_graph,
        scheduler=RoundRobinScheduler(resource_graph.num_cores),
    )
    start = time.perf_counter()
    result = dispatcher.run()
    elapsed = time.perf_counter() - start

    assert elapsed <= 60.0, f"1.3B block took {elapsed:.1f}s (limit 60s)"
    assert result.makespan_ps > 0
    assert result.gemm_macs > 0
    assert len(result.busy_ps_by_resource) >= 3 + 2 * hardware.cores
