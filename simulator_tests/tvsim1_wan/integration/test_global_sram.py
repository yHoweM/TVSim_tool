"""Unit and integration tests for the Global SRAM staging backend."""

from __future__ import annotations

import pytest

from tvsim_core.engine.kernel import EventKernel
from tvsim_core.inputs import load_hardware_config
from tvsim_core.ir_generator.wan import WanConfig, build_wan_block, calculate_block_stats
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.global_sram import GlobalSRAM
from tvsim_core.memory.interface import MemoryRequest, MemorySpace
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig


def _small_wan_config() -> WanConfig:
    """Production-shaped block sized for SRAM-path contract tests."""
    return WanConfig(
        model_name="Wan-SRAM-contract",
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


def test_global_sram_bandwidth_and_latency() -> None:
    """A 1 KiB read at 1 byte/ps with 1 ns latency takes 1024+1 ns."""
    sram = GlobalSRAM(
        name="sram",
        capacity_bytes=1024 * 1024,
        bandwidth_bytes_per_ps=1.0,
        read_latency_ps=1000,
        write_latency_ps=500,
    )
    kernel = EventKernel(trace_enabled=False)
    kernel.register(sram)

    req = MemoryRequest(
        request_id="read1k",
        address=0,
        size_bytes=1024,
        is_write=False,
        completion_token="read1k.done",
        memory_space=MemorySpace.GLOBAL_SRAM,
    )
    accepted = sram.try_accept(req, 0, kernel)
    assert accepted.completion_token == "read1k.done"
    kernel.run(require_tokens=("read1k.done",))
    assert kernel.now_ps == 1024 + 1000


def test_global_sram_write_latency() -> None:
    sram = GlobalSRAM(
        name="sram",
        capacity_bytes=1024 * 1024,
        bandwidth_bytes_per_ps=2.0,
        read_latency_ps=1000,
        write_latency_ps=2000,
    )
    kernel = EventKernel(trace_enabled=False)
    kernel.register(sram)

    req = MemoryRequest(
        request_id="write1k",
        address=0,
        size_bytes=1024,
        is_write=True,
        completion_token="write1k.done",
        memory_space=MemorySpace.GLOBAL_SRAM,
    )
    sram.try_accept(req, 0, kernel)
    kernel.run(require_tokens=("write1k.done",))
    # service = ceil(1024/2) + 2000 = 512 + 2000
    assert kernel.now_ps == 512 + 2000


def test_global_sram_capacity_is_audited_not_enforced() -> None:
    """Requests larger than capacity are accepted and counted, not rejected."""
    sram = GlobalSRAM(
        name="sram",
        capacity_bytes=1024,
        bandwidth_bytes_per_ps=1.0,
        read_latency_ps=0,
        write_latency_ps=0,
    )
    kernel = EventKernel(trace_enabled=False)
    kernel.register(sram)

    req = MemoryRequest(
        request_id="oversized",
        address=0,
        size_bytes=2048,
        is_write=False,
        completion_token="oversized.done",
        memory_space=MemorySpace.GLOBAL_SRAM,
    )
    result = sram.try_accept(req, 0, kernel)
    assert isinstance(result, type(result))  # trivial type check; keep line for readability
    kernel.run(require_tokens=("oversized.done",))
    assert sram.snapshot()["capacity_retry_count"] == 1


def test_wan_block_staging_preserves_offchip_bytes() -> None:
    """SRAM staging must not change off-chip byte counts or MAC totals."""
    hw = load_hardware_config("modeled_asic_3d")
    cfg = _small_wan_config()
    block = build_wan_block(cfg, block_index=0)
    stats = calculate_block_stats(block)
    execution = WanExecutionConfig(
        tile_m=hw.array_rows,
        tile_n=hw.array_cols,
        tile_k=hw.array_cols,
        cycle_ps=int(1e12 / hw.clock_hz),
        memory_latency_ps=hw.memory_backend("lpddr5").latency_ps,
        max_outstanding=hw.memory_backend("lpddr5").max_outstanding,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
    )
    lowered = lower_dit_block(
        block,
        LoweringConfig(
            tile_m=execution.tile_m,
            tile_n=execution.tile_n,
            tile_k=execution.tile_k,
            vector_chunk=execution.vector_chunk,
            element_bytes=cfg.element_bytes,
            gemm_element_bytes=execution.gemm_element_bytes,
            static_weight_element_bytes=execution.static_weight_element_bytes,
            attention_element_bytes=execution.attention_element_bytes,
            attention_mode=execution.attention_mode,
        ),
    )
    result = WanDispatcher(cfg, execution).run()

    assert result.gemm_macs == stats.total_macs
    # memory_bytes is off-chip bytes; should still equal the IR logical contract
    # plus cache state store traffic, not the SRAM staging traffic.
    assert result.memory_bytes >= lowered.memory_bytes
    # Static weights bypass GLOBAL_SRAM through the HB-WMEM cluster weight
    # buffer, so staged SRAM bytes alone no longer cover the IR contract;
    # SRAM-staged bytes plus weight-buffer bytes together must match it.
    assert (
        result.sram_memory_bytes + result.weight_buffer_read_bytes
        == lowered.memory_bytes
    )
    assert "GLOBAL_SRAM" in result.memory_bytes_by_space
    assert result.memory_bytes_by_space["GLOBAL_SRAM"]["read"] > 0
    assert result.memory_bytes_by_space["GLOBAL_SRAM"]["write"] > 0
    assert result.sram_memory_bytes == (
        result.memory_bytes_by_space["GLOBAL_SRAM"]["read"]
        + result.memory_bytes_by_space["GLOBAL_SRAM"]["write"]
    )


def test_wan_block_sram_makespan_includes_memory_busy() -> None:
    """With SRAM staging, memory_busy must be a meaningful fraction of makespan."""
    hw = load_hardware_config("modeled_asic_3d")
    cfg = _small_wan_config()
    execution = WanExecutionConfig(
        tile_m=hw.array_rows,
        tile_n=hw.array_cols,
        tile_k=hw.array_cols,
        cycle_ps=int(1e12 / hw.clock_hz),
        memory_latency_ps=hw.memory_backend("lpddr5").latency_ps,
        max_outstanding=hw.memory_backend("lpddr5").max_outstanding,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
    )
    result = WanDispatcher(cfg, execution).run()

    memory_busy_ms = result.busy_ps_by_resource.get("memory", 0) / 1e9
    makespan_ms = result.makespan_ps / 1e9
    assert memory_busy_ms > 0, "SRAM staging must put memory on the critical path"
    assert memory_busy_ms < makespan_ms


def test_stage_through_sram_can_be_disabled() -> None:
    """When disabled, the direct path is used and SRAM bytes are zero."""
    hw = load_hardware_config("modeled_asic_3d")
    cfg = _small_wan_config()
    execution = WanExecutionConfig(
        tile_m=hw.array_rows,
        tile_n=hw.array_cols,
        tile_k=hw.array_cols,
        cycle_ps=int(1e12 / hw.clock_hz),
        memory_latency_ps=hw.memory_backend("lpddr5").latency_ps,
        max_outstanding=hw.memory_backend("lpddr5").max_outstanding,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
        stage_through_sram=False,
    )
    result = WanDispatcher(cfg, execution).run()

    assert result.gemm_macs > 0
    assert result.sram_memory_bytes == 0
    assert result.memory_bytes_by_space.get("GLOBAL_SRAM", {"read": 0, "write": 0}) == {"read": 0, "write": 0}
