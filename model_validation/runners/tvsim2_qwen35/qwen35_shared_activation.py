"""P47 shared-activation producer writes and scalable banked address mapping.

B8 uses the original four-bank map. P95 grouped Decode scales the address map
and 64-KiB bank count for B16/B32 while retaining one serialized 256-B/cycle
transport, so larger groups cannot receive implicit additional bandwidth.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import ACTIVATION_KIND

KIB = 1024
BANK_BYTES = 128
SHARED_BANKS = 4
MAX_BATCH = 32
X_BASE = 0
Y_BASE = 32 * KIB  # Also reused by FFN residual after all GDN-Out reads.
CONTEXT_BASE = 64 * KIB
ATTN_RESIDUAL_BASE = 96 * KIB
H_BASE = 128 * KIB  # Also reused by LM-Head gather after the final layer.
SHARED_USED_BYTES = 224 * KIB
SHARED_CAPACITY_BYTES = 256 * KIB
TILE_BYTES = 128
SOURCES = {
    "x_load",
    "decode_gdn_gated_norm",
    "decode_gqa_context",
    "decode_gdn_residual",
    "decode_gqa_residual",
    "decode_ffn_residual",
    "decode_ffn_h",
    "lm_head_gather",
}


def _layout(batch: int) -> dict[str, Any]:
    if batch not in {1, 2, 4, 8, 16, 32}:
        raise ValueError("shared-activation batch must be a power of two between 1 and 32")
    layout_batch = max(8, batch)
    scale = layout_batch // 8
    x = 0
    y = 4 * layout_batch * KIB
    context = 8 * layout_batch * KIB
    attention = 12 * layout_batch * KIB
    h = 16 * layout_batch * KIB
    return {
        "X_BASE": x,
        "Y_BASE": y,
        "CONTEXT_BASE": context,
        "ATTN_RESIDUAL_BASE": attention,
        "H_BASE": h,
        "used_bytes": 28 * layout_batch * KIB,
        "capacity_bytes": scale * SHARED_CAPACITY_BYTES,
        "bank_count": scale * SHARED_BANKS,
        "regions_bytes": {
            "X": [x, 4 * layout_batch * KIB],
            "Y": [y, 4 * layout_batch * KIB],
            "GQA_context": [context, 4 * layout_batch * KIB],
            "attention_residual": [attention, 4 * layout_batch * KIB],
            "FFN_H_or_LM_input": [h, 12 * layout_batch * KIB],
        },
    }


def _bank_bytes(ranges: list[tuple[int, int]], batch: int = 8) -> dict[str, int]:
    layout = _layout(batch)
    result: Counter[str] = Counter()
    for address, size in ranges:
        assert address % BANK_BYTES == 0 and size % BANK_BYTES == 0 and size > 0
        assert address >= 0 and address + size <= layout["used_bytes"]
        for offset in range(0, size, BANK_BYTES):
            bank = ((address + offset) // BANK_BYTES) % layout["bank_count"]
            result[str(bank)] += BANK_BYTES
    return dict(sorted(result.items()))


def _source_ids(ops: list[dict[str, Any]], transfer: dict[str, Any]) -> list[int]:
    consumers = [ops[s] for s in transfer["succs"] if ops[s]["kind"] in {"decode_linear", "lm_head"}]
    assert len(consumers) == 1
    consumer = consumers[0]
    projection = consumer.get("projection")
    if consumer["kind"] == "lm_head":
        accepted = {"lm_head_gather"}
    elif projection == "ffn_down":
        accepted = {"decode_ffn_h"}
    elif projection == "gdn_out":
        accepted = {"decode_gdn_gated_norm"}
    elif projection == "gqa_out":
        accepted = {"decode_gqa_context"}
    elif projection in {"ffn_gate", "ffn_up"}:
        accepted = {"decode_gdn_residual", "decode_gqa_residual"}
    elif projection in {"gdn_qkv", "gdn_z", "gdn_ba", "gqa_q", "gqa_gate", "gqa_k", "gqa_v"}:
        accepted = {"x_load"}
    else:
        raise ValueError(f"unknown shared-activation consumer: {consumer['name']}")
    sources = [dep for dep in sorted(transfer["deps"]) if ops[dep]["kind"] in accepted]
    assert sources and all(ops[dep]["kind"] in SOURCES for dep in sources)
    return sources


def _location(op: dict[str, Any], batch: int) -> tuple[int, int, int]:
    """Return byte address, byte size and local-bank read ID for one producer."""
    kind = op["kind"]
    b = op.get("dtree_batch_index")
    layout = _layout(batch)
    if kind == "x_load":
        return layout["X_BASE"] + b * 4 * KIB, 4 * KIB, 32
    if kind == "decode_gdn_gated_norm":
        return layout["Y_BASE"] + b * 4 * KIB, 4 * KIB, 51
    if kind == "decode_gqa_context":
        head = int(re.search(r"_h(\d+)", op["name"]).group(1))
        return layout["CONTEXT_BASE"] + b * 4 * KIB + head * 256, 256, 52
    if kind in {"decode_gdn_residual", "decode_gqa_residual", "decode_ffn_residual"}:
        tile = int(re.search(r"_n(\d+)", op["name"]).group(1))
        base = layout["Y_BASE"] if kind == "decode_ffn_residual" else layout["ATTN_RESIDUAL_BASE"]
        return base + b * 4 * KIB + tile * TILE_BYTES, TILE_BYTES, 32
    if kind == "decode_ffn_h":
        tile = int(re.search(r"_H(\d+)", op["name"]).group(1))
        traffic = next(t for t in op["extra_port_traffic"] if t["reason"] == "ffn_h_port")
        return layout["H_BASE"] + b * 12 * KIB + tile * TILE_BYTES, TILE_BYTES, traffic["bank"]
    if kind == "lm_head_gather":
        return layout["H_BASE"], batch * 4 * KIB, 32
    raise ValueError(f"not a shared-activation producer: {op['name']} ({kind})")


def add_shared_activation_stores(ops: list[dict[str, Any]], batch: int) -> list[dict[str, Any]]:
    """Insert one producer write and route every explicit input read through it."""
    transfers = [op for op in ops if op["kind"] == ACTIVATION_KIND]
    source_map = {op["id"]: _source_ids(ops, op) for op in transfers}
    producers = sorted({source for sources in source_map.values() for source in sources})
    stores: dict[int, int] = {}
    for producer in producers:
        old = ops[producer]
        address, size, local_bank = _location(old, batch)
        store = {
            "id": len(ops),
            "name": f"{old['name']}_SharedWrite",
            "engine": "dma",
            "duration": 1,
            "kind": ACTIVATION_KIND,
            "core": old["core"],
            "deps": {producer},
            "succs": [],
            "activation_transfer_kib": size / KIB,
            "activation_direction": "write",
            "activation_source": "producer_local_output",
            "shared_activation_batch": batch,
            "shared_write_range": [address, size],
            "shared_bank_bytes": _bank_bytes([(address, size)], batch),
            "extra_port_traffic": [{
                "bank": local_bank,
                "read_kib": size / KIB,
                "write_kib": 0,
                "reason": "shared_store_local_read",
            }],
        }
        ops.append(store)
        stores[producer] = store["id"]

    for transfer in transfers:
        ranges = []
        for source in source_map[transfer["id"]]:
            store = ops[stores[source]]
            transfer["deps"].discard(source)
            transfer["deps"].add(store["id"])
            ranges.append(tuple(store["shared_write_range"]))
        transfer["activation_direction"] = "read"
        transfer["shared_activation_batch"] = batch
        transfer["shared_read_ranges"] = [list(item) for item in ranges]
        transfer["shared_bank_bytes"] = _bank_bytes(ranges, batch)
        transfer["activation_source"] = "banked_shared_activation_store"

    for op in ops:
        op["succs"] = []
    for op in ops:
        for dep in op["deps"]:
            ops[dep]["succs"].append(op["id"])
    return ops


def shared_activation_contract(ops: list[dict[str, Any]]) -> dict[str, Any]:
    batches = {
        op.get("shared_activation_batch", 8)
        for op in ops if op["kind"] == ACTIVATION_KIND
    }
    if not batches:
        batches = {8}
    if len(batches) != 1:
        raise ValueError("shared-activation operations must use one effective batch")
    batch = batches.pop()
    layout = _layout(batch)
    read_bytes = 0
    write_bytes = 0
    bank_read: Counter[str] = Counter()
    bank_write: Counter[str] = Counter()
    stores = 0
    for op in ops:
        if op["kind"] != ACTIVATION_KIND:
            continue
        size = round(op["activation_transfer_kib"] * KIB)
        bank_bytes = op["shared_bank_bytes"]
        assert sum(bank_bytes.values()) == size
        if op.get("activation_direction") == "write":
            write_bytes += size
            bank_write.update(bank_bytes)
            stores += 1
        else:
            read_bytes += size
            bank_read.update(bank_bytes)
    return {
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "total_bytes": read_bytes + write_bytes,
        "producer_store_events": stores,
        "bank_read_bytes": dict(bank_read),
        "bank_write_bytes": dict(bank_write),
        "bank_count": layout["bank_count"],
        "bank_interleave_bytes": BANK_BYTES,
        "effective_batch": batch,
        "used_capacity_bytes": layout["used_bytes"],
        "provisioned_capacity_bytes": layout["capacity_bytes"],
        "transport": "one serialized 256-B/cycle read or write stream; no same-cycle shared-store read/write",
        "regions_bytes": layout["regions_bytes"],
    }


def expected_shared_write_kib(batch: int) -> int:
    # Each layer writes X + attention output + attention residual + H = 24 KiB/batch.
    # FFN residual goes through the audited DRAM checkpoint and returns as next-layer X.
    return batch * (32 * 24 + 4)


def expected_shared_store_events(batch: int) -> int:
    # GDN: X,Y,32 attention residuals,96 H = 130 B events per layer.
    # GQA: X,16 contexts,32 attention residuals,96 H = 145 B events per layer.
    return batch * (24 * 130 + 8 * 145) + 1
