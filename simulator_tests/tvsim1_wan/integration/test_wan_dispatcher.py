from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.factory import create_memory_backends
from tvsim_core.memory.interface import MemoryRequest, MemorySpace
from tvsim_core.memory.router import MemoryRouter
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig, run_wan
from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.inputs import load_hardware_config
from tvsim_core.dispatch.cache_dit import CachePath
from tvsim_core.ir_generator.wan import WanConfig, build_wan_block, calculate_block_stats, load_wan


WAN13B_PROFILE = "wan21_1_3b_480p"
WAN14B_PROFILE = "wan21_14b_480p"


def _tiny_wan_config() -> WanConfig:
    """A tiny, fast-to-lower Wan-shaped block for dispatcher logic tests."""

    return WanConfig(
        model_name="Wan-tiny-dispatch-test",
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


def _tiny_execution(
    memory_latency_ps: int = 1_000,
    **kwargs: Any,
) -> WanExecutionConfig:
    defaults = dict(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=8,
        cycle_ps=1_000,
        memory_latency_ps=memory_latency_ps,
        max_outstanding=128,
        schedule_pattern="WHM",
        warmup_steps=1,
        fn_blocks=1,
    )
    defaults.update(kwargs)
    return WanExecutionConfig(**defaults)


class FakeRamulator:
    pending = 0

    def __init__(self) -> None:
        self._requests: list[dict] = []

    def try_send(self, request_id, address, is_write, source_id, size_bytes):
        self._requests.append(
            {
                "request_id": request_id,
                "address": address,
                "is_write": is_write,
                "source_id": source_id,
                "size_bytes": size_bytes,
            }
        )
        self.pending = len(self._requests)
        return True

    def tick(self, cycles=1):
        return None

    def take_completions(self):
        completions = [
            {
                "request_id": request["request_id"],
                "arrive": 0,
                "depart": 1,
                "type_id": 1 if request["is_write"] else 0,
                "source_id": request["source_id"],
                "size_bytes": request["size_bytes"],
            }
            for request in self._requests
        ]
        self._requests.clear()
        self.pending = 0
        return completions


def test_wan_dispatcher_runs_one_block_with_cache_dit() -> None:
    config = _tiny_wan_config()
    result = run_wan(config, _tiny_execution())

    stats = calculate_block_stats(build_wan_block(config))
    assert result.gemm_macs == 3 * stats.total_macs
    assert result.executed_blocks_by_state == {"W": 1, "H": 1, "M": 1}
    assert [execution.path for execution in result.cache_executions] == [
        CachePath.WARMUP,
        CachePath.HIT,
        CachePath.MISS,
    ]
    assert result.makespan_ps > 0
    assert result.busy_ps_by_resource["pe_array"] > 0
    assert result.busy_ps_by_resource["vector_pipeline"] > 0
    assert result.busy_ps_by_resource["memory"] > 0


def test_wan_tile_events_run_full_fused_block_on_hardware_resource_graph() -> None:
    config = _tiny_wan_config()
    hardware = load_hardware_config("modeled_asic_3d")
    execution = replace(
        WanExecutionConfig.from_hardware_config("modeled_asic_3d"),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        vector_chunk=64,
        aggregate_folds=False,
        coarse_gemm=False,
        coarse_vector=False,
        memory_timing_mode="tile_events",
        tile_buffer_slots=2,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
        attention_mode="fused_tiled",
    )
    graph_config = ResourceGraphConfig.from_hardware_config(
        hardware,
        dtype=execution.gemm_compute_dtype,
        dma_burst_bytes=64,
    )
    graph = ResourceGraph(graph_config)
    result = WanDispatcher(
        config,
        execution,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(graph.num_cores),
        trace_enabled=False,
    ).run()

    assert result.makespan_ps > 0
    assert sum(
        result.busy_ps_by_resource[f"pe_core{core}"] > 0
        for core in range(graph.num_cores)
    ) == graph.num_cores
    assert graph_config.noc_link_bytes_per_cycle == 256
    assert graph.noc.transferred_bytes > 0
    assert result.weight_buffer_read_bytes > 0
    assert result.weight_buffer_write_bytes > 0
    assert result.local_sram_read_bytes > 0
    assert result.rf_write_bytes > 0


def test_wan_dispatcher_accepts_explicit_dual_memory_router() -> None:
    config = _tiny_wan_config()
    fixed = run_wan(config, _tiny_execution())

    # Inject a fake Ramulator so the test does not require a real LPDDR5 model.
    hybrid_router = MemoryRouter(
        create_memory_backends(
            hb_wmem_backend="fixed",
            lpddr5_backend="ramulator",
            fixed_latency_ps=1_000,
            max_outstanding=128,
            lpddr5_simulation=FakeRamulator(),
            memory_cycle_ps=1_000,
        )
    )
    hybrid = WanDispatcher(config, _tiny_execution(), memory_router=hybrid_router).run()

    # Both should complete the same logical work.
    assert fixed.gemm_macs == hybrid.gemm_macs == 3 * calculate_block_stats(
        build_wan_block(config)
    ).total_macs
    assert fixed.executed_blocks_by_state == hybrid.executed_blocks_by_state
    assert fixed.makespan_ps > 0 and hybrid.makespan_ps > 0

    assert hybrid_router.backend_for(MemorySpace.HB_WMEM).name == "hb_wmem"
    assert hybrid_router.backend_for(MemorySpace.LPDDR5).technology == "LPDDR5"


def test_wan_dispatcher_lowering_counts_match_ir_contract() -> None:
    config = _tiny_wan_config()
    block = build_wan_block(config)
    lowering = LoweringConfig(
        tile_m=4, tile_n=4, tile_k=4, vector_chunk=8, element_bytes=config.element_bytes
    )
    lowered = lower_dit_block(block, lowering)
    stats = calculate_block_stats(block)

    assert lowered.gemm_macs == stats.total_macs
    assert all(transfer.size_bytes > 0 for transfer in lowered.memory_transfers)

    # Static weights route to HB-WMEM; dynamic attention tensors stay on LPDDR5.
    static_weight_spaces = {
        transfer.memory_space
        for operator in lowered.operators
        if operator.kind == "gemm"
        for transfer in operator.memory_transfers
        if transfer.traffic_class.name == "STATIC_WEIGHT"
    }
    assert MemorySpace.HB_WMEM in static_weight_spaces


def test_real_wan13b_ir_macs_and_bytes_are_zero_error() -> None:
    config = load_wan(WAN13B_PROFILE)
    block = build_wan_block(config)
    stats = calculate_block_stats(block)

    t, h, l, d, f = (
        config.visual_tokens,
        config.hidden,
        config.text_len,
        config.text_dim,
        config.ffn_hidden,
    )
    expected_macs = {
        "self_q_proj": t * h * h,
        "self_k_proj": t * h * h,
        "self_v_proj": t * h * h,
        "self_qk": config.heads * t * t * config.head_dim,
        "self_pv": config.heads * t * config.head_dim * t,
        "self_out_proj": t * h * h,
        "cross_q_proj": t * h * h,
        "cross_k_proj": l * d * h,
        "cross_v_proj": l * d * h,
        "cross_qk": config.heads * t * l * config.head_dim,
        "cross_pv": config.heads * t * config.head_dim * l,
        "cross_out_proj": t * h * h,
        "ffn_up": t * h * f,
        "ffn_down": t * f * h,
    }
    for name, expected in expected_macs.items():
        assert stats.op_macs[name] == expected
    assert stats.total_macs == sum(expected_macs.values())

    # Logical byte accounting: every tensor element plus static weight matrices.
    tensors = {tensor.tensor_id: tensor for tensor in block.tensors}
    for op in block.ops:
        short = op.op_id.split(".", 1)[1]
        if op.kind != "gemm":
            continue
        elements = sum(
            __import__("math").prod(tensors[name].shape) for name in (*op.inputs, *op.outputs)
        )
        if bool(op.attrs["static_weight"]):
            elements += int(op.attrs["k"]) * int(op.attrs["n"])
        assert stats.op_logical_bytes[short] == elements * config.element_bytes


def test_real_wan14b_ir_has_expected_total_macs() -> None:
    config = load_wan(WAN14B_PROFILE)
    stats = calculate_block_stats(build_wan_block(config))
    # 14B has more heads and a wider FFN; just sanity-check the magnitude.
    assert stats.total_macs > 1e12


def test_wan_dispatcher_rejects_bad_execution_config() -> None:
    with pytest.raises(ValueError, match="schedule_pattern"):
        WanExecutionConfig(schedule_pattern="WHMX")
    with pytest.raises(ValueError, match="warmup"):
        WanExecutionConfig(schedule_pattern="H", warmup_steps=1)


def test_wan_dispatcher_pe_backends_produce_same_macs() -> None:
    config = _tiny_wan_config()
    expected_macs = 3 * calculate_block_stats(build_wan_block(config)).total_macs

    for backend in ("event_driven", "analytical"):
        result = run_wan(config, _tiny_execution(pe_backend=backend))
        assert result.gemm_macs == expected_macs
        assert result.makespan_ps > 0

    # SCALE-Sim v2 is invoked per tile; disable coarse mode so tiles are small.
    scalesim_execution = _tiny_execution(
        pe_backend="scalesim", coarse_gemm=False, coarse_vector=False
    )
    result = run_wan(config, scalesim_execution)
    assert result.gemm_macs == expected_macs
    assert result.makespan_ps > 0


def test_wan_dispatcher_operator_timing_is_consistent() -> None:
    """Per-operator timing windows must be non-negative and bounded by makespan."""

    config = _tiny_wan_config()
    result = run_wan(config, _tiny_execution(schedule_pattern="W"))

    assert result.operator_timing
    max_end = 0
    for op_id, (start_ps, end_ps) in result.operator_timing.items():
        assert 0 <= start_ps <= end_ps <= result.makespan_ps, f"bad window for {op_id}"
        max_end = max(max_end, end_ps)
        # Timing key may carry optional iteration prefix and step/branch prefix.
        parts = op_id.split(".")
        # Find the 'block0' part and use it plus the remainder as the base id.
        try:
            block_index = parts.index("block0")
        except ValueError:
            block_index = 0
        base_id = ".".join(parts[block_index:])
        assert base_id in result.operator_executions, f"missing execution count for {base_id}"
    assert max_end <= result.makespan_ps


def test_wan_dispatcher_memory_bytes_by_space_routes_weights_to_hb_wmem() -> None:
    """Per-MemorySpace byte accounting must put static weights on HB-WMEM (read-only)
    and activation/output traffic on LPDDR5, and reconcile to total memory_bytes."""

    config = _tiny_wan_config()
    result = run_wan(config, _tiny_execution(schedule_pattern="W"))

    by_space = result.memory_bytes_by_space
    assert set(by_space) >= {"HB-WMEM", "LPDDR5"}
    hb = by_space["HB-WMEM"]
    lp = by_space["LPDDR5"]
    # Static projection/FFN weights are read-only.
    assert hb["write"] == 0
    assert hb["read"] > 0
    # LPDDR5 carries activation reads and output writes.
    assert lp["read"] > 0
    assert lp["write"] > 0
    # Per-space total must reconcile to the dispatcher's memory_bytes.
    total = hb["read"] + hb["write"] + lp["read"] + lp["write"]
    assert total == result.memory_bytes
