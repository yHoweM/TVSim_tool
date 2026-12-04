"""P92: tensor/buffer address-reuse sensitivity on the P89 final request phases."""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback import (
    GLOBAL_CYCLE_PS,
    MEMORY_CYCLE_PS,
    _jsonl,
    run_ramulator,
)

ROOT = Path(__file__).resolve().parents[3]
P89 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_service_chain_causal_replay/qwen35_service_chain_causal_replay_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_address_reuse_sensitivity/qwen35_address_reuse_sensitivity_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p92_Qwen35_三请求地址复用敏感性_20261204.md"
WORK = OUTPUT.parent / "artifacts"
TX_BYTES = 32


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _regions() -> dict[tuple[Any, ...], dict[str, int]]:
    regions = {("weight",): {"base": 0, "bytes": 32768}}
    base = 32768
    for core in range(2):
        for name in ("x0", "x3", "xstore"):
            regions[(name, core)] = {"base": base, "bytes": 16384}
            base += 16384
    return regions


def _region_for_flow(flow: dict[str, Any]) -> tuple[Any, ...]:
    local = flow["op_id"] % 4
    if local == 1:
        return ("weight",)
    return ({0: "x0", 2: "xstore", 3: "x3"}[local], flow["core"])


def _map_requests(
    flows: list[dict[str, Any]], requests: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_flow = {flow["flow_id"]: flow for flow in flows}
    regions = _regions()
    mapped = []
    for request in requests:
        flow = by_flow[request["flow_id"]]
        region_key = _region_for_flow(flow)
        region = regions[region_key]
        index = int(request["request_id"].rsplit(":r", 1)[1])
        offset = index * TX_BYTES
        assert offset < region["bytes"]
        address = region["base"] + offset
        mapped.append({
            **request,
            "original_address": request["address"],
            "address": address,
            "channel": (address // TX_BYTES) % 5,
            "region": list(region_key),
            "region_base": region["base"],
            "region_offset_bytes": offset,
            "service_request_id": flow["op_id"] // 4,
            "service_local_op_id": flow["op_id"] % 4,
            "core": flow["core"],
        })
    return mapped


def _run_stage(
    stage: str,
    original: dict[str, Any],
    flows: list[dict[str, Any]],
) -> dict[str, Any]:
    requests = _map_requests(flows, _load(ROOT / original["request_file"]))
    request_path = WORK / f"mapped_{stage}_requests.jsonl"
    completion_path = WORK / f"mapped_{stage}_completions.jsonl"
    _jsonl(request_path, requests)
    raw, run_stats = run_ramulator(requests)
    rows = []
    for request in requests:
        rows.append({
            "request_id": request["request_id"],
            "flow_id": request["flow_id"],
            "op_id": request["op_id"],
            "address": request["address"],
            "channel": request["channel"],
            "region": request["region"],
            **raw[request["request_id"]],
        })
    _jsonl(completion_path, rows)
    by_flow: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_flow.setdefault(row["flow_id"], []).append(row)
    original_completions = {
        row["flow_id"]: row["dram_completion_global_cycle"] for row in original["flows"]
    }
    flow_results = []
    for flow in flows:
        completed = by_flow[flow["flow_id"]]
        completion_mem = max(row["observed_completion_memory_cycle"] for row in completed)
        completion_global = ceil(completion_mem * MEMORY_CYCLE_PS / GLOBAL_CYCLE_PS)
        flow_results.append({
            "flow_id": flow["flow_id"],
            "op_id": flow["op_id"],
            "core": flow["core"],
            "requests": len(completed),
            "region": list(_region_for_flow(flow)),
            "p89_completion_global_cycle": original_completions[flow["flow_id"]],
            "mapped_completion_global_cycle": completion_global,
            "completion_delta_cycles": completion_global - original_completions[flow["flow_id"]],
        })
    return {
        "stage": stage,
        "request_count": len(requests),
        "unique_address_count": len({row["address"] for row in requests}),
        "unique_original_address_count": len({row["original_address"] for row in requests}),
        "request_file": str(request_path.relative_to(ROOT)),
        "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "queue_retries": run_stats["queue_retries"],
        "p89_queue_retries": original["queue_retries"],
        "per_channel": run_stats["per_channel"],
        "flows": flow_results,
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p89 = json.loads(P89.read_text(encoding="utf-8"))
    final = p89["iterations"][-1]
    flows = final["flows"]
    read_flows = [
        flow for flow in flows
        if any(row["flow_id"] == flow["flow_id"] for row in final["read_dram"]["flows"])
    ]
    write_flows = [
        flow for flow in flows
        if any(row["flow_id"] == flow["flow_id"] for row in final["write_dram"]["flows"])
    ]
    read = _run_stage("read", final["read_dram"], read_flows)
    write = _run_stage("write", final["write_dram"], write_flows)
    flow_results = read["flows"] + write["flows"]
    deltas = [row["completion_delta_cycles"] for row in flow_results]
    regions = [
        {"region": list(key), **value}
        for key, value in _regions().items()
    ]
    all_mapped = _load(ROOT / read["request_file"]) + _load(ROOT / write["request_file"])
    weight_sets = []
    for op_id in (1, 5, 9):
        weight_sets.append({
            row["address"] for row in all_mapped
            if row["op_id"] == op_id
        })
    assert weight_sets[0] == weight_sets[1] == weight_sets[2]
    document = {
        "schema": "tvsim.qwen35_address_reuse_sensitivity.v1",
        "scope": {
            "status": "P89 final-iteration request issue phases are preserved while addresses are remapped and Ramulator2 is rerun once per read/write stage",
            "weight_reuse": "request-local op IDs 1/5/9 share one 32-KiB weight region across all three sequential requests",
            "private_buffers": "each core has distinct 16-KiB x0, x3 and xstore regions reused across its sequential requests; regions do not overlap",
            "channels": "32-B cacheline round-robin over five channels using the mapped address",
            "coverage": "one-pass address sensitivity only; no event reinjection, new fixed point, production tensor map or candidate ranking",
        },
        "input_sha256": {"P89": hashlib.sha256(P89.read_bytes()).hexdigest()},
        "p89_fixed_point_cycles": p89["fixed_point_cycles"],
        "regions": regions,
        "address_footprint_bytes": sum(region["bytes"] for region in regions),
        "p89_packed_footprint_bytes": final["dram_total_bytes"],
        "request_count": read["request_count"] + write["request_count"],
        "unique_address_count": len({row["address"] for row in all_mapped}),
        "p89_unique_address_count": (
            read["unique_original_address_count"] + write["unique_original_address_count"]
        ),
        "read": read,
        "write": write,
        "completion_delta_min_cycles": min(deltas),
        "completion_delta_max_cycles": max(deltas),
        "completion_delta_mean_cycles": sum(deltas) / len(deltas),
        "changed_flow_count": sum(delta != 0 for delta in deltas),
        "limitations": [
            "Request issue phases are frozen from P89; mapped completions are not fed back into the event scheduler or iterated to a new fixed point",
            "The static regions demonstrate explicit reuse rules but are not a compiler-generated or final physical tensor allocation",
            "Five independent cacheline-interleaved channels remain an abstract controller/PHY model",
            "No production Qwen latency, throughput, energy, thermal or candidate-ranking conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P92 — Qwen3.5-9B三请求地址复用敏感性", "",
        "日期：2026-12-04  ",
        "状态：固定P89最终请求相位，显式复用权重和各核私有buffer地址，并分别重跑全部读写Ramulator2请求。", "",
        "## 1. 为什么需要这个实验", "",
        "P89每个物理flow使用唯一递增地址，三请求重复权重没有落到同一区域。本轮隔离地址复用与cacheline通道映射的影响，不混入事件时序重估。", "",
        "## 2. 地址图与守恒", "",
        "- 三请求op 1/5/9共享同一32-KiB权重区；每核各有16-KiB `x0/x3/xstore`，跨顺序请求复用且核间不重叠。",
        f"- 地址占用从P89唯一布局**{document['p89_packed_footprint_bytes']:,} → {document['address_footprint_bytes']:,} bytes**；请求总数仍为**{document['request_count']}**。",
        f"- 唯一32-B地址数从**{document['p89_unique_address_count']} → {document['unique_address_count']}**；通道按映射地址每32-B轮转五通道。", "",
        "## 3. Ramulator2一遍对照", "",
        f"- 读：{read['request_count']}请求，retry **{read['p89_queue_retries']} → {read['queue_retries']}**；写：{write['request_count']}请求，retry **{write['p89_queue_retries']} → {write['queue_retries']}**。",
        f"- 21条物理flow中**{document['changed_flow_count']}条**完成周期改变；Δmin/mean/max = **{min(deltas):+d}/{document['completion_delta_mean_cycles']:+.3f}/{max(deltas):+d} cycles**。", "",
        "| 阶段 | 请求 | 唯一原地址 | 唯一映射地址 | P89 retry | 映射retry |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 读 | {read['request_count']} | {read['unique_original_address_count']} | {read['unique_address_count']} | {read['p89_queue_retries']} | {read['queue_retries']} |",
        f"| 写 | {write['request_count']} | {write['unique_original_address_count']} | {write['unique_address_count']} | {write['p89_queue_retries']} | {write['queue_retries']} |", "",
        "## 4. 边界与证据", "",
        "- 请求到达相位固定在P89最终轮；本轮**没有回灌事件调度或形成新不动点**，因此不报告新makespan。",
        "- 显式区域证明复用规则，但不是编译器或最终物理tensor分配；不产生生产Qwen或候选排名结论。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 映射请求与完成：`model_validation/evidence/tvsim2_qwen35/qwen35_address_reuse_sensitivity/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_address_reuse_sensitivity",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_address_reuse_sensitivity.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "requests": document["request_count"],
        "unique_addresses": document["unique_address_count"],
        "p89_unique_addresses": document["p89_unique_address_count"],
        "changed_flows": document["changed_flow_count"],
        "completion_delta_min_mean_max": [
            document["completion_delta_min_cycles"],
            document["completion_delta_mean_cycles"],
            document["completion_delta_max_cycles"],
        ],
        "read_retries": [read["p89_queue_retries"], read["queue_retries"]],
        "write_retries": [write["p89_queue_retries"], write["queue_retries"]],
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
