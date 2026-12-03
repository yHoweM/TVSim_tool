"""P47 shared-activation producer writes and four-bank address mapping.

Only producers of the explicit linear-input contract are materialized here.
Other cross-core GDN/GQA macro-op traffic remains outside this model.  The
shared store has a single serialized 256-B/cycle read/write transport, so a
bank can never receive a read and write in the same cycle.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import ACTIVATION_KIND

KIB = 1024
BANK_BYTES = 128
SHARED_BANKS = 4
MAX_BATCH = 8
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


def _bank_bytes(ranges: list[tuple[int, int]]) -> dict[str, int]:
    result: Counter[str] = Counter()
    for address, size in ranges:
        assert address % BANK_BYTES == 0 and size % BANK_BYTES == 0 and size > 0
        assert address >= 0 and address + size <= SHARED_USED_BYTES
        for offset in range(0, size, BANK_BYTES):
            bank = ((address + offset) // BANK_BYTES) % SHARED_BANKS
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
    if kind == "x_load":
        return X_BASE + b * 4 * KIB, 4 * KIB, 32
    if kind == "decode_gdn_gated_norm":
        return Y_BASE + b * 4 * KIB, 4 * KIB, 51
    if kind == "decode_gqa_context":
        head = int(re.search(r"_h(\d+)", op["name"]).group(1))
        return CONTEXT_BASE + b * 4 * KIB + head * 256, 256, 52
    if kind in {"decode_gdn_residual", "decode_gqa_residual", "decode_ffn_residual"}:
        tile = int(re.search(r"_n(\d+)", op["name"]).group(1))
        base = Y_BASE if kind == "decode_ffn_residual" else ATTN_RESIDUAL_BASE
        return base + b * 4 * KIB + tile * TILE_BYTES, TILE_BYTES, 32
    if kind == "decode_ffn_h":
        tile = int(re.search(r"_H(\d+)", op["name"]).group(1))
        traffic = next(t for t in op["extra_port_traffic"] if t["reason"] == "ffn_h_port")
        return H_BASE + b * 12 * KIB + tile * TILE_BYTES, TILE_BYTES, traffic["bank"]
    if kind == "lm_head_gather":
        return H_BASE, batch * 4 * KIB, 32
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
            "shared_write_range": [address, size],
            "shared_bank_bytes": _bank_bytes([(address, size)]),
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
        transfer["shared_read_ranges"] = [list(item) for item in ranges]
        transfer["shared_bank_bytes"] = _bank_bytes(ranges)
        transfer["activation_source"] = "four_bank_shared_activation_store"

    for op in ops:
        op["succs"] = []
    for op in ops:
        for dep in op["deps"]:
            ops[dep]["succs"].append(op["id"])
    return ops


def shared_activation_contract(ops: list[dict[str, Any]]) -> dict[str, Any]:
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
        "bank_count": SHARED_BANKS,
        "bank_interleave_bytes": BANK_BYTES,
        "used_capacity_bytes": SHARED_USED_BYTES,
        "provisioned_capacity_bytes": SHARED_CAPACITY_BYTES,
        "transport": "one serialized 256-B/cycle read or write stream; no same-cycle shared-store read/write",
        "regions_bytes": {
            "X": [X_BASE, 32 * KIB],
            "Y": [Y_BASE, 32 * KIB],
            "GQA_context": [CONTEXT_BASE, 32 * KIB],
            "attention_residual": [ATTN_RESIDUAL_BASE, 32 * KIB],
            "FFN_H_or_LM_input": [H_BASE, 96 * KIB],
        },
    }


def expected_shared_write_kib(batch: int) -> int:
    # Each layer writes X + attention output + attention residual + H = 24 KiB/batch.
    # FFN residual goes through the audited DRAM checkpoint and returns as next-layer X.
    return batch * (32 * 24 + 4)


def expected_shared_store_events(batch: int) -> int:
    # GDN: X,Y,32 attention residuals,96 H = 130 B events per layer.
    # GQA: X,16 contexts,32 attention residuals,96 H = 145 B events per layer.
    return batch * (24 * 130 + 8 * 145) + 1
