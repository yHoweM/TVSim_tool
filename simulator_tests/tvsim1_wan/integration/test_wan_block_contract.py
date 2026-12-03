"""Contract audit: Wan2.1 single-block MAC and logical bytes must match IR.

This test enforces the block-workload acceptance criterion: MAC and byte counts derived from
the lowered operators must be identical (error = 0) to the independent
arithmetic re-computation from the WorkloadIR.
"""

from __future__ import annotations

import pytest

from tvsim_core.inputs import load_ai_workload_config, load_hardware_config
from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.ir_generator.wan import WanConfig, build_wan_block, calculate_block_stats


@pytest.fixture
def wan_cfg() -> WanConfig:
    return load_ai_workload_config("wan21_1_3b_480p").to_wan_config()


@pytest.fixture
def hw_cfg():
    return load_hardware_config("modeled_asic_3d")


def test_ir_contract_macs_and_bytes_zero_error(wan_cfg: WanConfig, hw_cfg) -> None:
    """Lowering preserves every MAC and logical operand byte."""
    block = build_wan_block(wan_cfg, block_index=0)
    stats = calculate_block_stats(block)

    lowering = LoweringConfig(
        tile_m=hw_cfg.array_rows,
        tile_n=hw_cfg.array_cols,
        tile_k=hw_cfg.array_cols,
        vector_chunk=512,
        element_bytes=wan_cfg.element_bytes,
        aggregate_folds=True,
        coarse_vector=True,
        coarse_gemm=True,
        attention_mode="materialized",
        shared_lpddr5_2d=False,
    )
    lowered = lower_dit_block(block, lowering)

    assert lowered.gemm_macs == stats.total_macs
    assert lowered.memory_bytes == stats.total_logical_bytes

    for op in lowered.operators:
        short = op.op_id.split(".", 1)[-1]
        assert op.memory_bytes == stats.op_logical_bytes[short], (
            f"{short}: lowered {op.memory_bytes} != contract {stats.op_logical_bytes[short]}"
        )


def test_event_simulation_macs_match_contract(wan_cfg: WanConfig, hw_cfg) -> None:
    """End-to-end event simulation reports the same MAC total as the IR contract."""
    single_cfg = WanConfig(
        model_name=wan_cfg.model_name,
        visual_tokens=wan_cfg.visual_tokens,
        hidden=wan_cfg.hidden,
        heads=wan_cfg.heads,
        head_dim=wan_cfg.head_dim,
        ffn_hidden=wan_cfg.ffn_hidden,
        blocks=1,
        text_len=wan_cfg.text_len,
        text_dim=wan_cfg.text_dim,
        cfg_branches=1,
        dtype=wan_cfg.dtype,
    )
    execution = WanExecutionConfig(
        tile_m=hw_cfg.array_rows,
        tile_n=hw_cfg.array_cols,
        tile_k=hw_cfg.array_cols,
        cycle_ps=int(1e12 / hw_cfg.clock_hz),
        memory_latency_ps=hw_cfg.memory_backend("lpddr5").latency_ps,
        max_outstanding=hw_cfg.memory_backend("lpddr5").max_outstanding,
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
    )
    result = WanDispatcher(single_cfg, execution).run()
    stats = calculate_block_stats(build_wan_block(wan_cfg, block_index=0))

    assert result.gemm_macs == stats.total_macs
    assert result.executed_blocks_by_state == {"W": 1, "H": 0, "M": 0}


def test_qkv_fanout_not_serialized(wan_cfg: WanConfig) -> None:
    """self_norm must feed all three Q/K/V projections as independent consumers."""
    block = build_wan_block(wan_cfg, block_index=0)
    tensors = {t.tensor_id: t for t in block.tensors}
    norm = tensors["block0.self_norm"]
    qkv = {"block0.self_q_proj", "block0.self_k_proj", "block0.self_v_proj"}
    assert set(norm.consumers) == qkv

    # Verify operator data dependencies: all three depend only on self_norm.
    ops = {op.op_id: op for op in block.ops}
    for name in ("block0.self_q_proj", "block0.self_k_proj", "block0.self_v_proj"):
        assert ops[name].data_deps == ("block0.self_norm",)


def test_attention_shape_matches_config(wan_cfg: WanConfig) -> None:
    """Q/K/V and score/context tensors have the expected Wan dimensions."""
    block = build_wan_block(wan_cfg, block_index=0)
    tensors = {t.tensor_id: t for t in block.tensors}

    t = wan_cfg.visual_tokens
    h = wan_cfg.hidden
    heads = wan_cfg.heads
    head_dim = wan_cfg.head_dim
    ffn = wan_cfg.ffn_hidden
    l = wan_cfg.text_len
    d = wan_cfg.text_dim

    assert tensors["block0.self_q"].shape == (t, h)
    assert tensors["block0.self_k"].shape == (t, h)
    assert tensors["block0.self_v"].shape == (t, h)
    assert tensors["block0.self_scores"].shape == (heads, t, t)
    assert tensors["block0.self_context"].shape == (t, h)
    assert tensors["block0.ffn_up"].shape == (t, ffn)
    assert tensors["block0.ffn_down"].shape == (t, h)

    assert tensors["block0.cross_k"].shape == (l, h)
    assert tensors["block0.cross_v"].shape == (l, h)
    assert tensors["block0.cross_scores"].shape == (heads, t, l)

    # Head-dim consistency.
    assert heads * head_dim == h
