"""Exactness contracts for quiescent full-event cycle skipping."""

from __future__ import annotations

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.engine.deterministic_cycle_skip import (
    capture_cycle_boundary,
    fast_forward_cycles,
    safe_repetition_count,
)
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.ir_generator.wan import WanConfig
from tvsim_core.memory.bandwidth_modeled import BandwidthQueuedMemory


def _wan() -> WanConfig:
    return WanConfig(
        model_name="cycle-skip-contract",
        visual_tokens=4,
        hidden=16,
        heads=2,
        head_dim=8,
        ffn_hidden=32,
        blocks=5,
        text_len=2,
        text_dim=8,
        cfg_branches=1,
        dtype="bf16",
    )


def _execution(*, cycle_skipping: bool) -> WanExecutionConfig:
    return WanExecutionConfig(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=8,
        aggregate_folds=False,
        coarse_vector=False,
        coarse_gemm=False,
        memory_timing_mode="tile_events",
        tile_buffer_slots=2,
        cycle_ps=1_000,
        memory_latency_ps=10,
        hb_wmem_latency_ps=10,
        lpddr5_bandwidth_bytes_per_ps=1.0,
        hb_wmem_bandwidth_bytes_per_ps=1.0,
        max_outstanding=128,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
        attention_mode="fused_tiled",
        attention_kv_tile=4,
        gemm_element_bytes=1,
        static_weight_element_bytes=2,
        attention_element_bytes=1,
        local_sram_capacity_bytes=1 << 16,
        deterministic_cycle_skipping=cycle_skipping,
    )


def _graph() -> ResourceGraph:
    return ResourceGraph(
        ResourceGraphConfig(
            num_cores=2,
            pe_rows=4,
            pe_cols=4,
            cycle_ps=1_000,
            dtype="int8",
            retain_event_history=False,
            sram_capacity_bytes=1 << 20,
            sram_num_banks=4,
            sram_latency_ps=20,
            sram_bank_queue_depth=64,
            sram_interleave_bytes=4,
            local_sram_capacity_bytes=1 << 16,
            local_sram_num_banks=4,
            local_sram_latency_ps=20,
            local_sram_bank_queue_depth=64,
            local_sram_interleave_bytes=4,
            system_dma_burst_bytes=64,
            system_dma_max_outstanding=32,
            system_dma_queue_depth=64,
            dma_burst_bytes=64,
            dma_max_outstanding=32,
            dma_queue_depth=64,
            noc_credits=32,
        )
    )


def _run(*, cycle_skipping: bool):
    return WanDispatcher(
        _wan(),
        _execution(cycle_skipping=cycle_skipping),
        resource_graph=_graph(),
        trace_enabled=False,
    ).run()


def test_repeated_wan_blocks_match_explicit_full_event_execution() -> None:
    explicit = _run(cycle_skipping=False)
    skipped = _run(cycle_skipping=True)

    assert explicit.explicit_block_executions == 5
    assert explicit.cycle_skipped_block_executions == 0
    assert skipped.explicit_block_executions == 2
    assert skipped.cycle_skipped_block_executions == 3
    for field_name in (
        "makespan_ps",
        "busy_ps_by_resource",
        "memory_bytes",
        "gemm_memory_bytes",
        "vector_memory_bytes",
        "sram_memory_bytes",
        "gemm_macs",
        "vector_elements",
        "operator_executions",
        "operator_timing",
        "memory_bytes_by_space",
        "local_sram_read_bytes",
        "local_sram_write_bytes",
        "rf_read_bytes",
        "rf_write_bytes",
        "weight_buffer_read_bytes",
        "weight_buffer_write_bytes",
        "vector_ops_by_opcode",
    ):
        assert getattr(skipped, field_name) == getattr(explicit, field_name)


def test_capacity_pressure_transition_limits_cycle_skip() -> None:
    memory = BandwidthQueuedMemory(
        "lpddr5",
        latency_ps=10,
        bandwidth_bytes_per_ps=1.0,
        capacity_bytes=500,
        resident_bytes=50,
    )
    kernel = EventKernel(trace_enabled=False)
    kernel.register(memory)

    memory._streamed_bytes = 100
    before = capture_cycle_boundary(kernel, (memory.name,))
    memory._streamed_bytes = 200
    kernel.now_ps = 100
    after = capture_cycle_boundary(kernel, (memory.name,))

    assert before.state_sha256 == after.state_sha256
    assert safe_repetition_count(kernel, before, after, 10) == 2
    assert fast_forward_cycles(kernel, before, after, 10) == 2
    assert memory._streamed_bytes == 400
    assert kernel.now_ps == 300
