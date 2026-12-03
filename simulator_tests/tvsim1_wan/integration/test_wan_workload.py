from __future__ import annotations

from math import prod

import pytest

from tvsim_core.ir_generator.wan import (
    block_contract,
    build_wan_block,
    calculate_block_stats,
    load_wan,
)


PROFILES = {
    "wan21_1_3b_480p": (32760, 1536, 12, 128, 8960, 30),
    "wan21_14b_480p": (32760, 5120, 40, 128, 13824, 40),
}


def _load(profile_name: str):
    return load_wan(profile_name)


def _independent_macs(config) -> dict[str, int]:
    t, h, l, d, f = (
        config.visual_tokens,
        config.hidden,
        config.text_len,
        config.text_dim,
        config.ffn_hidden,
    )
    return {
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


def _independent_logical_bytes(block, element_bytes: int) -> dict[str, int]:
    tensors = {tensor.tensor_id: prod(tensor.shape) for tensor in block.tensors}
    result = {}
    for op in block.ops:
        name = op.op_id.split(".", 1)[1]
        elements = sum(tensors[tensor_id] for tensor_id in (*op.inputs, *op.outputs))
        if op.kind == "gemm" and op.attrs["static_weight"]:
            elements += int(op.attrs["k"]) * int(op.attrs["n"])
        result[name] = elements * element_bytes
    return result


@pytest.mark.parametrize("profile_name,expected", PROFILES.items())
def test_wan_profile_shapes_fanout_and_head_batches(profile_name, expected) -> None:
    config = _load(profile_name)
    assert (
        config.visual_tokens,
        config.hidden,
        config.heads,
        config.head_dim,
        config.ffn_hidden,
        config.blocks,
    ) == expected
    assert (config.text_len, config.text_dim, config.cfg_branches, config.dtype) == (
        512,
        4096,
        2,
        "bf16",
    )

    block = build_wan_block(config)
    tensors = {tensor.tensor_id: tensor for tensor in block.tensors}
    ops = {op.op_id: op for op in block.ops}
    assert tensors["block0.self_scores"].shape == (
        config.heads,
        config.visual_tokens,
        config.visual_tokens,
    )
    assert tensors["block0.cross_scores"].shape == (
        config.heads,
        config.visual_tokens,
        config.text_len,
    )
    assert tensors["block0.cross_k"].shape == (config.text_len, config.hidden)

    self_qkv = [ops[f"block0.self_{name}_proj"] for name in ("q", "k", "v")]
    assert {op.data_deps for op in self_qkv} == {("block0.self_norm",)}
    assert not any(
        left.op_id in right.deps
        for left in self_qkv
        for right in self_qkv
        if left is not right
    )
    assert tensors["block0.text"].consumers == (
        "block0.cross_k_proj",
        "block0.cross_v_proj",
    )

    for name in ("self_qk", "self_pv", "cross_qk", "cross_pv"):
        assert ops[f"block0.{name}"].attrs["batch"] == config.heads
        assert ops[f"block0.{name}"].attrs["k"] in (
            config.head_dim,
            config.visual_tokens,
            config.text_len,
        )
    assert all(
        isinstance(op.attrs["static_weight"], bool)
        for op in block.ops
        if op.kind == "gemm"
    )
    assert {
        op.op_id.split(".", 1)[1]
        for op in block.ops
        if op.kind == "gemm" and not op.attrs["static_weight"]
    } == {"self_qk", "self_pv", "cross_qk", "cross_pv"}


@pytest.mark.parametrize("profile_name", PROFILES)
def test_wan_macs_and_logical_bytes_recompute_exactly(profile_name) -> None:
    config = _load(profile_name)
    block = build_wan_block(config)
    measured = calculate_block_stats(block)

    independent_macs = _independent_macs(config)
    expected_macs = {
        op.op_id.split(".", 1)[1]: independent_macs.get(
            op.op_id.split(".", 1)[1], 0
        )
        for op in block.ops
    }
    independent_bytes = _independent_logical_bytes(block, 2)
    assert dict(measured.op_macs) == expected_macs
    assert dict(measured.op_logical_bytes) == independent_bytes
    assert abs(measured.total_macs - sum(independent_macs.values())) == 0
    assert abs(measured.total_logical_bytes - sum(independent_bytes.values())) == 0


def test_workload_contract_is_resource_independent() -> None:
    for profile_name in PROFILES:
        contract = block_contract(_load(profile_name))
        assert contract["single_block"]["total_macs"] > 0
        assert contract["single_block"]["total_logical_bytes"] > 0
        assert "cycle" not in contract
