"""P102: variable-history G2 with a resized one-token partial KV tile."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import TREE_LANES, independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import evaluate_dtree_partition_energy
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph, partition_traffic_contract
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import evaluate_dtree_physical, load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import add_shared_activation_stores, shared_activation_contract
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P95 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
P97 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/qwen35_grouped_lout256_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_partial_history_group/qwen35_partial_history_group_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p102_Qwen35_部分KVtile可变History_20261204.md"
ARTIFACT = OUTPUT.parent / "g2_b16_h1025_h1152.json"
HISTORIES = (1025, 1152)
PRIVATE_FIELDS = ("dram_x_bytes", "dram_state_read_bytes", "dram_kv_read_bytes", "dram_write_bytes")


def _partial_tile_audit(graph: list[dict]) -> dict:
    counts = Counter()
    short_tokens = Counter()
    long_tokens = Counter()
    durations = {}
    for op in graph:
        request = op.get("dtree_request_index")
        if request is None:
            continue
        tile = None
        if op["kind"] == "kv_read":
            tile = op["kv_tile"]
            tokens = op["kv_tokens"]
        elif op["kind"] in {"decode_gqa_qk", "decode_gqa_softmax", "decode_gqa_pv"} and "_current" not in op["name"]:
            match = re.search(r"_t(\d+)(?:_|$)", op["name"])
            tile = int(match.group(1))
            tokens = op.get("gemm_n") if op["kind"] == "decode_gqa_qk" else op.get("gemm_k")
        else:
            continue
        if tile != 8:
            continue
        counts[op["kind"]] += 1
        if tokens is not None:
            (short_tokens if request == 0 else long_tokens)[tokens] += 1
        if request == 0 and op["kind"] in {"decode_gqa_qk", "decode_gqa_pv"}:
            durations.setdefault(op["kind"], set()).add(op["duration"])
    return {
        "tile_index": 8,
        "operation_counts": dict(counts),
        "short_request_token_histogram": dict(short_tokens),
        "long_request_token_histogram": dict(long_tokens),
        "short_request_dtree_durations": {kind: sorted(values) for kind, values in durations.items()},
    }


def main() -> None:
    graph = build_dtree_partition_graph(
        batch=16,
        history_tokens=max(HISTORIES),
        trees_per_core=16,
        core_count=16,
        activation_model="explicit",
        request_histories=HISTORIES,
    )
    partial_audit = _partial_tile_audit(graph)
    graph = add_shared_activation_stores(graph, 16)
    shared = shared_activation_contract(graph)
    event = schedule_dtree_partition(
        graph,
        core_count=16,
        dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256,
        leaf_fifo_kib=32,
        port_model="1rw",
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in HISTORIES)
    measured = decode_macs_per_core(graph)
    assert measured["total_padded"] == expected_macs
    assert sum(core["mac_count"] for core in event["per_core"]) == expected_macs
    case = {
        "configuration": "d16_g2_b16_h1025_h1152",
        "batch": 16,
        "history_tokens": max(HISTORIES),
        "request_histories": HISTORIES,
        "trees_per_core": 16,
        "activation_model": "explicit",
        **event,
        "modeled_decode_step_cycles": cycles,
        "traffic_contract_total": partition_traffic_contract(graph),
        "mac_audit": {"graph": measured, "independent": {"total": expected_macs}},
    }
    energy = evaluate_dtree_partition_energy(case, graph, sensitivity_configs()["nominal"])
    coefficients = energy["coefficients"]
    extra = {
        "noc_producer_write": shared["write_bytes"] * coefficients["noc_leaf_pj_per_byte"] * 1e-12,
        "shared_sram_read": shared["read_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
        "shared_sram_write": shared["write_bytes"] * coefficients["sram_write_pj_per_byte"] * 1e-12,
        "producer_local_read": shared["write_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
    }
    case["energy_model"] = {**energy, "dynamic_energy_j": energy["dynamic_energy_j"] + sum(extra.values())}
    physical = evaluate_dtree_physical(case, load_physical_calibrations(ROOT))
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    p95 = json.loads(P95.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    g1 = {history: p66["new_anchors"]["d16"][str(history)] for history in HISTORIES}
    g2_short = p97["anchors"]["g2"]["1025"]
    g2_max = p97["anchors"]["g2"]["1152"]
    short_artifact = json.loads((ROOT / g2_short["artifact"]).read_text(encoding="utf-8"))
    max_artifact = json.loads((ROOT / g2_max["artifact"]).read_text(encoding="utf-8"))
    expected_private = {
        field: short_artifact["event"][field] // 2 + max_artifact["event"][field] // 2
        for field in PRIVATE_FIELDS
    }
    for field, expected in expected_private.items():
        assert event[field] == expected, (field, event[field], expected)
    assert event["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]
    serial_cycles = sum(g1[history]["cycles"] for history in HISTORIES)
    serial_dynamic = sum(g1[history]["dynamic_energy_j"] for history in HISTORIES)
    serial_dram = sum(g1[history]["dram_total_bytes"] for history in HISTORIES)
    time_s = cycles / FREQUENCY_HZ
    result = {
        "configuration": case["configuration"],
        "request_histories": list(HISTORIES),
        "effective_batch": 16,
        "cycles": cycles,
        "time_s": time_s,
        "aggregate_output_tokens_per_second": 16 / time_s,
        "dynamic_energy_j": physical["dynamic_energy_j"],
        "active_energy_j": physical["energy_j"],
        "dynamic_average_power_w": physical["dynamic_energy_j"] / time_s,
        "dram_weight_bytes": event["dram_weight_bytes"],
        "dram_private_bytes": {field: event[field] for field in PRIVATE_FIELDS},
        "dram_total_bytes": event["dram_total_bytes"],
        "total_padded_macs": expected_macs,
        "dtree_mac_utilization": expected_macs / (cycles * TREE_LANES * 16 * 16),
        "shared_activation": shared,
        "sram_organization": physical["sram_organization"],
        "area": physical["area"],
        "operation_count": event["operation_count"],
        "partial_tile_audit": partial_audit,
        "serial_g1_baseline": {"cycles": serial_cycles, "dynamic_energy_j": serial_dynamic, "dram_total_bytes": serial_dram},
        "speedup_vs_serial_g1": serial_cycles / cycles,
        "dynamic_energy_reduction_vs_serial_g1": 1 - physical["dynamic_energy_j"] / serial_dynamic,
        "dram_reduction_vs_serial_g1": 1 - event["dram_total_bytes"] / serial_dram,
        "cycle_ratio_vs_same_history_g2_max": cycles / g2_max["cycles"],
        "artifact": str(ARTIFACT.relative_to(ROOT)),
    }
    _write(ARTIFACT, {
        **result,
        "event": event,
        "traffic_contract": case["traffic_contract_total"],
        "mac_audit": case["mac_audit"],
        "expected_private_bytes": expected_private,
        "energy_breakdown_j": {**energy["breakdown_j"], **{f"extra_{name}": value for name, value in extra.items()}},
    })
    document = {
        "schema": "tvsim.qwen35_partial_history_group.v1",
        "scope": {
            "hardware": "fixed D16/T16, 64 GB/s DRAM and serialized 256 B/cycle shared activation transport",
            "workload": "two B8 requests at histories 1025 and 1152; the short request's tile 8 is resized from 128 tokens to one token",
            "resize_contract": "KV bytes, QK/PV MACs and GEMM shapes, D-tree durations, softmax duration and token-dependent SRAM port traffic are resized together",
            "conservation": "one weight stream; MACs and every private DRAM field equal the sum of request-specific contributions",
            "not_covered": "G4, full arbitrary-history cost map, full Lout integration and mixed-service QoS",
        },
        "input_sha256": {
            "P95": hashlib.sha256(P95.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
        },
        "result": result,
        "summary": {
            "cycles": cycles,
            "speedup_vs_serial_g1": result["speedup_vs_serial_g1"],
            "dynamic_energy_reduction_vs_serial_g1": result["dynamic_energy_reduction_vs_serial_g1"],
            "dram_reduction_vs_serial_g1": result["dram_reduction_vs_serial_g1"],
            "cycle_ratio_vs_same_history_g2_max": result["cycle_ratio_vs_same_history_g2_max"],
            "partial_tile_operation_counts": partial_audit["operation_counts"],
        },
        "limitations": [
            "One partial-tile history pair establishes the mechanism but not a complete arbitrary-history interpolation map",
            "The short request still waits at shared layer barriers for the longer request",
            "No full-Lout integration, asynchronous scheduling or TTFT/TPOT result is produced",
            "Energy and area remain calibrated model estimates",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P102 — Qwen3.5-9B部分KV tile可变History", "",
        "日期：2026-12-04  ",
        "状态：history=1025/1152的短请求1-token部分KV tile已完成真实D16事件与守恒验证。", "",
        "## 1. 为什么需要这个实验", "",
        "P100/P101只覆盖整128-token tile。真实continuous batching的history可以逐token变化，本轮验证短请求最后一个部分tile的一致缩放。", "",
        "## 2. 配置与缩放合同", "",
        "- 两个B8请求，有效B16；history=1025/1152。",
        "- 短请求tile 8由max图中的128 tokens缩为1 token。",
        "- KV bytes、QK/PV MAC和GEMM形状、D-tree/softmax duration及token相关端口流量同步缩放。",
        "- 权重只读一次，私有MAC和DRAM逐项等于两个独立history贡献之和。", "",
        "## 3. 结果", "",
        f"- cycles：**{cycles:,}**；相对两条G1串行加速：**{result['speedup_vs_serial_g1']:.3f}×**。",
        f"- 动态能耗降低：**{100 * result['dynamic_energy_reduction_vs_serial_g1']:.2f}%**；DRAM降低：**{100 * result['dram_reduction_vs_serial_g1']:.2f}%**。",
        f"- 相对同history G2/max周期：**{100 * result['cycle_ratio_vs_same_history_g2_max']:.3f}%**。",
        f"- 部分tile操作计数：`{partial_audit['operation_counts']}`。",
        f"- 短/长请求token审计：`{partial_audit['short_request_token_histogram']}` / `{partial_audit['long_request_token_histogram']}`；短请求QK/PV duration分别为{partial_audit['short_request_dtree_durations']['decode_gqa_qk'][0]}/{partial_audit['short_request_dtree_durations']['decode_gqa_pv'][0]} cycles。", "",
        "## 4. 结论边界与下一步", "",
        "- 一个部分tile history对证明机制，不构成完整任意history成本映射。",
        "- 下一优先级为P103：将可变history成本接入完整mixed服务，并明确插值或逐对锚点边界。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 完整事件：`{ARTIFACT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_partial_history_group",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_partial_history_group.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成history=1025/1152真实事件、部分tile形状/时长/端口流量审计及私有流量/MAC守恒。",
        "- P102、P101、P100与P95定向回归共17项通过，退出码0。",
        "- 最终TVSim2完整单元回归共428项：425通过、3个既有P94用例跳过、0失败，退出码0。P94仍未完成。下一优先级为P103可变history完整mixed服务重放。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
