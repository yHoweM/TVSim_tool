"""Tests for the fused-tiled attention traffic model.

Verifies that:
- fused_tiled mode eliminates O(T^2) scores/probs off-chip traffic
- materialized mode explicitly writes the full attention matrices
- shared_lpddr5_2d routes static weights to LPDDR5 instead of HB-WMEM
- end-to-end dispatcher memory_bytes_by_space matches closed-form expectations
"""

from __future__ import annotations

from math import prod

from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.memory.interface import MemorySpace
from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig, build_tiny_dit_block


def _tiny_config() -> TinyDiTConfig:
    return TinyDiTConfig(
        tokens=128,
        hidden=256,
        heads=4,
        blocks=1,
        cfg_branches=1,
        ffn_hidden=512,
        dtype="bf16",
        schedule_pattern="WHM",
        warmup_steps=1,
        fn_blocks=1,
        tile_m=64,
        tile_n=64,
        tile_k=64,
        vector_chunk=512,
        cycle_ps=1000,
        memory_latency_ps=1000,
    )


def _small_wan_config():
    """Production-shaped Wan block small enough for end-to-end traffic tests."""
    from tvsim_core.ir_generator.wan import WanConfig

    return WanConfig(
        model_name="Wan-traffic-contract",
        visual_tokens=16,
        hidden=32,
        heads=4,
        head_dim=8,
        ffn_hidden=64,
        blocks=1,
        text_len=8,
        text_dim=16,
        cfg_branches=1,
        dtype="bf16",
    )


def _operator_by_name(lowered_block, short_name: str):
    for op in lowered_block.operators:
        if op.op_id.split(".")[-1] == short_name:
            return op
    raise KeyError(short_name)


def test_materialized_attention_writes_full_scores_to_lpddr5() -> None:
    """Materialized mode writes QK scores and softmax probabilities off chip."""
    config = _tiny_config()
    workload = build_tiny_dit_block(config)
    lowering = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=2, attention_mode="materialized",
    )
    block = lower_dit_block(workload, lowering)

    H, T, D = config.heads, config.tokens, config.hidden // config.heads
    expected_scores_bytes = H * T * T * 2

    qk = _operator_by_name(block, "qk")
    qk_writes = [t for t in qk.memory_transfers if t.is_write]
    assert len(qk_writes) == 1
    assert qk_writes[0].size_bytes == expected_scores_bytes
    assert qk_writes[0].memory_space == MemorySpace.LPDDR5

    softmax = _operator_by_name(block, "softmax")
    assert len(softmax.memory_transfers) == 2
    softmax_reads = [t for t in softmax.memory_transfers if not t.is_write]
    softmax_writes = [t for t in softmax.memory_transfers if t.is_write]
    assert softmax_reads[0].size_bytes == expected_scores_bytes
    assert softmax_writes[0].size_bytes == expected_scores_bytes

    pv = _operator_by_name(block, "pv")
    pv_reads = [t for t in pv.memory_transfers if not t.is_write]
    pv_p_read = pv_reads[0]
    assert pv_p_read.size_bytes == expected_scores_bytes


def test_fused_tiled_attention_eliminates_scores_traffic() -> None:
    """Fused mode: no O(T^2) scores/probs off-chip traffic."""
    config = _tiny_config()
    workload = build_tiny_dit_block(config)
    lowering = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=2, attention_mode="fused_tiled",
    )
    block = lower_dit_block(workload, lowering)

    H, T, D = config.heads, config.tokens, config.hidden // config.heads
    scores_bytes = H * T * T * 2
    qkv_bytes = H * T * D * 2

    qk = _operator_by_name(block, "qk")
    qk_writes = [t for t in qk.memory_transfers if t.is_write]
    assert len(qk_writes) == 0, "fused QK must not write scores to off-chip"
    qk_reads = [t for t in qk.memory_transfers if not t.is_write]
    assert len(qk_reads) == 2
    assert all(t.memory_space == MemorySpace.LPDDR5 for t in qk_reads)
    assert sum(t.size_bytes for t in qk_reads) == 2 * qkv_bytes

    softmax = _operator_by_name(block, "softmax")
    assert len(softmax.memory_transfers) == 0, "fused softmax must have zero off-chip traffic"

    pv = _operator_by_name(block, "pv")
    pv_reads = [t for t in pv.memory_transfers if not t.is_write]
    pv_writes = [t for t in pv.memory_transfers if t.is_write]
    assert len(pv_reads) == 1, "fused PV reads only V (P is in SRAM)"
    assert pv_reads[0].size_bytes == qkv_bytes
    assert len(pv_writes) == 1
    assert pv_writes[0].size_bytes == qkv_bytes


def test_fused_attention_saves_4xT_squared_per_layer() -> None:
    """The total traffic difference between modes is exactly 4*H*T*T*element_bytes."""
    config = _tiny_config()
    workload = build_tiny_dit_block(config)
    elem = 2

    mat_lowering = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=elem, attention_mode="materialized",
    )
    fused_lowering = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=elem, attention_mode="fused_tiled",
    )

    mat_block = lower_dit_block(workload, mat_lowering)
    fused_block = lower_dit_block(workload, fused_lowering)

    mat_attn_bytes = sum(
        op.memory_bytes for op in mat_block.operators
        if op.op_id.split(".")[-1] in ("qk", "softmax", "pv")
    )
    fused_attn_bytes = sum(
        op.memory_bytes for op in fused_block.operators
        if op.op_id.split(".")[-1] in ("qk", "softmax", "pv")
    )

    H, T = config.heads, config.tokens
    expected_savings = 4 * H * T * T * elem
    assert mat_attn_bytes - fused_attn_bytes == expected_savings


def test_shared_lpddr5_2d_routes_weights_to_lpddr5() -> None:
    """shared_lpddr5_2d=True routes static weights to LPDDR5, not HB-WMEM."""
    config = _tiny_config()
    workload = build_tiny_dit_block(config)

    shared_lowering = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=2, shared_lpddr5_2d=True,
    )
    block = lower_dit_block(workload, shared_lowering)

    q_proj = _operator_by_name(block, "q_proj")
    weight_transfers = [
        t for t in q_proj.memory_transfers
        if t.traffic_class.value == "static_weight"
    ]
    assert len(weight_transfers) == 1
    assert weight_transfers[0].memory_space == MemorySpace.LPDDR5

    sep_lowering = LoweringConfig(
        tile_m=64, tile_n=64, tile_k=64, vector_chunk=512,
        element_bytes=2, shared_lpddr5_2d=False,
    )
    sep_block = lower_dit_block(workload, sep_lowering)
    sep_q_proj = _operator_by_name(sep_block, "q_proj")
    sep_weight = [
        t for t in sep_q_proj.memory_transfers
        if t.traffic_class.value == "static_weight"
    ]
    assert len(sep_weight) == 1
    assert sep_weight[0].memory_space == MemorySpace.HB_WMEM


def test_end_to_end_fused_dispatcher_traffic() -> None:
    """End-to-end: WanDispatcher with fused_tiled produces no O(T^2) LPDDR5 writes."""
    from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
    config = _small_wan_config()

    mat_exec = WanExecutionConfig(
        attention_mode="materialized",
        schedule_pattern="WHM",
        memory_latency_ps=1000,
    )
    fused_exec = WanExecutionConfig(
        attention_mode="fused_tiled",
        schedule_pattern="WHM",
        memory_latency_ps=1000,
    )

    mat_result = WanDispatcher(config, mat_exec, trace_enabled=False).run()
    fused_result = WanDispatcher(config, fused_exec, trace_enabled=False).run()

    assert fused_result.memory_bytes < mat_result.memory_bytes
    assert fused_result.memory_bytes > 0

    H = config.heads
    T = config.visual_tokens
    L = config.text_len
    n_attn_execs = mat_result.operator_executions.get("block0.self_qk", 0)
    # Materialization writes BF16 QK scores, reads and writes BF16 softmax
    # tensors, then reads quantized probabilities at the INT8 PV boundary.
    bytes_per_materialized_score = (
        3 * config.element_bytes + mat_exec.attention_element_bytes
    )
    expected_savings = (
        n_attn_execs * H * T * (T + L) * bytes_per_materialized_score
    )
    actual_savings = mat_result.memory_bytes - fused_result.memory_bytes
    assert actual_savings == expected_savings, (
        f"expected {expected_savings} bytes saved, got {actual_savings}"
    )


def test_end_to_end_shared_lpddr5_routes_all_weight_to_lpddr5() -> None:
    """End-to-end: shared_lpddr5_2d=True puts all weight traffic on LPDDR5."""
    from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
    config = _small_wan_config()

    shared_exec = WanExecutionConfig(
        shared_lpddr5_2d=True,
        attention_mode="fused_tiled",
        schedule_pattern="WHM",
        memory_latency_ps=1000,
    )
    result = WanDispatcher(config, shared_exec, trace_enabled=False).run()

    hb = result.memory_bytes_by_space.get("HB-WMEM", {"read": 0, "write": 0})
    assert hb["read"] == 0, "shared_lpddr5_2d must route zero weight reads to HB-WMEM"
    assert hb["write"] == 0

    lp = result.memory_bytes_by_space["LPDDR5"]
    assert lp["read"] > 0
