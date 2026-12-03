from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tvsim_core.ir_generator.ir import WorkloadIR
from tvsim_core.lowering.dit_block import lower_dit_block, validate_dit_block
from tvsim_core.dispatch.cache_dit import CachePath
from tvsim_core.dispatch.dispatcher import run_tiny_dit
from tvsim_core.ir_generator.tiny_dit import build_tiny_dit_block, load_tiny_dit


FIXTURE = Path(__file__).parent.parent / "fixtures/tiny_dit.json"


def test_tiny_block_shapes_dtype_and_qkv_fanout() -> None:
    config = load_tiny_dit(FIXTURE)
    assert (config.tokens, config.hidden, config.heads, config.blocks, config.cfg_branches) == (
        8,
        16,
        2,
        1,
        1,
    )
    block = build_tiny_dit_block(config)
    validate_dit_block(block)
    assert all(tensor.dtype == "bf16" for tensor in block.tensors)
    assert {tensor.tensor_id: tensor.shape for tensor in block.tensors}["block0.scores"] == (
        2,
        8,
        8,
    )

    ops = {op.op_id: op for op in block.ops}
    qkv = [ops[f"block0.{name}_proj"] for name in ("q", "k", "v")]
    assert {op.data_deps for op in qkv} == {("block0.norm1",)}
    assert not any(
        left.op_id in right.deps
        for left in qkv
        for right in qkv
        if left is not right
    )

    bad_tensor = replace(block.tensors[1], dtype="fp32")
    bad = WorkloadIR(
        block.schema_version,
        (block.tensors[0], bad_tensor, *block.tensors[2:]),
        block.ops,
        block.metadata,
    )
    with pytest.raises(ValueError, match="declared dtype"):
        validate_dit_block(bad)


def test_lowering_accounts_gemm_vector_and_memory_work() -> None:
    config = load_tiny_dit(FIXTURE)
    lowered = lower_dit_block(build_tiny_dit_block(config), config)

    assert lowered.gemm_macs == 26_624
    assert lowered.vector_elements == 1_680
    assert lowered.gemm_memory_bytes == 12_288
    assert lowered.vector_memory_bytes == 5_120
    assert lowered.memory_bytes == 17_408
    qk_tiles = next(op.tasks for op in lowered.operators if op.op_id == "block0.qk")
    assert {tile.parent_op for tile in qk_tiles} == {"block0.qk"}
    assert {tile.tile_id.split(".h", 1)[1][0] for tile in qk_tiles} == {"0", "1"}


def test_whm_end_to_end_dispatch_is_dynamic_and_traceable() -> None:
    result = run_tiny_dit(FIXTURE)

    assert [execution.path for execution in result.cache_executions] == [
        CachePath.WARMUP,
        CachePath.HIT,
        CachePath.MISS,
    ]
    assert result.executed_blocks_by_state == {"W": 1, "H": 1, "M": 1}
    assert set(result.operator_executions.values()) == {3}
    assert result.gemm_macs == 3 * 26_624
    assert result.vector_elements == 3 * 1_680
    # Three blocks plus W's 3 stores, H's 3 loads, and M's 2 loads + 3 stores.
    assert result.memory_bytes == 3 * 17_408 + 11 * 256
    assert result.gemm_memory_bytes == 3 * 12_288
    assert result.vector_memory_bytes == 3 * 5_120
    assert result.cache_memory_bytes == 11 * 256

    tile_records = [
        record
        for record in result.trace_records
        if record.kind == "tile_issue"
    ]
    assert tile_records
    assert all(
        record.payload["tile_id"].startswith(record.payload["parent_op"])
        for record in tile_records
    )

    assert result.makespan_ps > 0
    assert result.busy_ps_by_resource["pe_array"] > 0
    assert result.busy_ps_by_resource["vector_pipeline"] > 0
    assert result.busy_ps_by_resource["memory"] > 0
    assert result.total_busy_ps != result.makespan_ps
