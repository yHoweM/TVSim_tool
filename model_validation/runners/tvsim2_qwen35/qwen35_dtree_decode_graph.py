"""Single-D-core, all-batch Qwen3.5 Decode graph with 64-lane trees (P43).

Linear projections are shared across all batches so each FP8 weight is fetched
once.  Attention, vector work, GDN state and GQA KV remain per-batch operations.
State and historical-KV buffers acquire explicit inter-batch lifetime deps, so
weight reuse does not implicitly require B copies of the persistent state/KV
working buffers.  The existing event scheduler is reused with one active core.
"""
from __future__ import annotations

from copy import deepcopy
from math import ceil
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    BODY_LAYERS,
    HIDDEN,
    LM_HEAD_LOGICAL_TILES,
    build_qwen35_decode_graph,
    independent_decode_macs_per_core,
)

SHARED_KINDS = {
    "decode_linear",
    "lm_head",
    "lm_head_consume",
    "decode_lm_barrier",
    "lm_head_gather",
}
TREE_LANES = 64
# ASAP7 bf16_dtree64: one registered multiply stage + six registered add levels.
TREE_PIPELINE_CYCLES = 7


def dtree_gemv_cycles(n: int, k: int, batch: int, trees: int) -> int:
    """N/T groups of K/64 dots for each batch, II=1 plus pipeline latency."""
    return ceil(n / trees) * ceil(k / TREE_LANES) * batch + TREE_PIPELINE_CYCLES


def _add_dependency(ops: list[dict[str, Any]], op_id: int, dependency: int) -> None:
    if dependency not in ops[op_id]["deps"]:
        ops[op_id]["deps"].add(dependency)
        ops[dependency]["succs"].append(op_id)


def build_dtree_decode_graph(
    batch: int = 8,
    history_tokens: int = 1024,
    trees: int = 16,
) -> list[dict[str, Any]]:
    if batch not in {1, 2, 4, 8}:
        raise ValueError("batch must be 1, 2, 4 or 8")
    if trees not in {1, 2, 4, 8, 16, 32, 64}:
        raise ValueError("trees must be a power of two between 1 and 64")
    source = build_qwen35_decode_graph(
        batch=batch,
        history_tokens=history_tokens,
        lm_tile_count=LM_HEAD_LOGICAL_TILES,
    )
    ops: list[dict[str, Any]] = []
    mapping: dict[tuple[int, int | None], int] = {}
    instances: dict[int, list[int | None]] = {}

    for op in source:
        batches = [None] if op["kind"] in SHARED_KINDS else list(range(batch))
        instances[op["id"]] = batches
        for batch_index in batches:
            new_op = deepcopy(op)
            new_op["id"] = len(ops)
            new_op["name"] = op["name"] if batch_index is None else f"{op['name']}_b{batch_index}"
            new_op["deps"] = set()
            new_op["succs"] = []
            new_op["dtree_batch_index"] = batch_index
            new_op["dtree_trees"] = trees
            mapping[(op["id"], batch_index)] = new_op["id"]
            ops.append(new_op)

    for op in source:
        for batch_index in instances[op["id"]]:
            new_id = mapping[(op["id"], batch_index)]
            new_op = ops[new_id]
            for dep in op["deps"]:
                dep_op = source[dep]
                if op["kind"] in SHARED_KINDS and dep_op["kind"] not in SHARED_KINDS:
                    new_op["deps"].update(mapping[(dep, b)] for b in range(batch))
                elif dep_op["kind"] in SHARED_KINDS:
                    new_op["deps"].add(mapping[(dep, None)])
                else:
                    new_op["deps"].add(mapping[(dep, batch_index)])
            for dep in new_op["deps"]:
                ops[dep]["succs"].append(new_id)

            kind = op["kind"]
            if kind == "decode_linear":
                new_op["mac_count"] = op["mac_count"] * batch
                new_op["gemm_m"] = batch
                new_op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], batch, trees)
                new_op["weight_consumer_bytes_per_cycle"] = TREE_LANES * trees / batch
                scaled_ports = []
                for traffic in op.get("extra_port_traffic", []):
                    scaled = deepcopy(traffic)
                    if traffic["reason"] != "weight_port":
                        scaled["read_kib"] *= batch
                        scaled["write_kib"] *= batch
                    scaled_ports.append(scaled)
                new_op["extra_port_traffic"] = scaled_ports
            elif kind == "lm_head":
                new_op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], batch, trees)
                new_op["weight_consumer_bytes_per_cycle"] = TREE_LANES * trees / batch
            elif new_op["engine"] == "sa" and kind not in SHARED_KINDS:
                if kind == "decode_gdn_state_update":
                    # Short-K outer products are packed across tree lanes.
                    new_op["duration"] = ceil(op["mac_count"] / (TREE_LANES * trees)) + TREE_PIPELINE_CYCLES
                else:
                    new_op["duration"] = dtree_gemv_cycles(op["gemm_n"], op["gemm_k"], 1, trees)

    by_name = {op["name"]: op["id"] for op in ops}
    # One recurrent-state working set is reused across batches within each layer.
    for layer in range(BODY_LAYERS):
        if layer % 4 == 3:
            continue
        for batch_index in range(1, batch):
            load = by_name[f"L{layer}_StateLoad_b{batch_index}"]
            previous_store = by_name[f"L{layer}_StateStore_b{batch_index - 1}"]
            _add_dependency(ops, load, previous_store)

    # Historical double buffers and current-K/V banks cannot be overwritten by
    # batch b until batch b-1 has consumed the corresponding KV group.
    for layer in range(3, BODY_LAYERS, 4):
        for group in range(4):
            for batch_index in range(1, batch):
                # Heads 4g..4g+3 belong to this KV group.
                previous_consumers = [
                    op["id"] for op in ops
                    if op["kind"] == "decode_gqa_pv"
                    and op["name"].startswith(f"L{layer}_PV_h")
                    and op["name"].endswith(f"_b{batch_index - 1}")
                    and 4 * group <= int(op["name"].split("_h")[1].split("_")[0]) < 4 * group + 4
                ]
                assert len(previous_consumers) == 4 * 2 * (ceil(history_tokens / 128) + 1)
                for tile in range(min(2, ceil(history_tokens / 128))):
                    load = by_name[f"L{layer}_KVRead_g{group}_t{tile}_b{batch_index}"]
                    for consumer in previous_consumers:
                        _add_dependency(ops, load, consumer)
    return ops


def independent_dtree_macs(batch: int, history_tokens: int) -> dict[str, int]:
    per_batch = independent_decode_macs_per_core(batch, history_tokens)
    body = per_batch["body"] * batch
    lm_head = batch * HIDDEN * 248320
    return {
        "body_per_batch": per_batch["body"],
        "body": body,
        "lm_head": lm_head,
        "total": body + lm_head,
        "lm_head_logical_tiles": LM_HEAD_LOGICAL_TILES,
        "lm_head_padding_tiles": 0,
    }
