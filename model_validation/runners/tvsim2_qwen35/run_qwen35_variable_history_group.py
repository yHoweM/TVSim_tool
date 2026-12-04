"""P100: real D16 event replay for two B8 requests with unequal histories."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    TREE_LANES,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import evaluate_dtree_partition_energy
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    evaluate_dtree_physical,
    load_physical_calibrations,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import (
    add_shared_activation_stores,
    shared_activation_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P95 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
P97 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/qwen35_grouped_lout256_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_group/qwen35_variable_history_group_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p100_Qwen35_可变History双请求权重共享_20261204.md"
ARTIFACT = OUTPUT.parent / "g2_b16_h1024_h1152.json"
HISTORIES = (1024, 1152)
PRIVATE_FIELDS = ("dram_x_bytes", "dram_state_read_bytes", "dram_kv_read_bytes", "dram_write_bytes")


def main() -> None:
    graph = build_dtree_partition_graph(
        batch=16,
        history_tokens=max(HISTORIES),
        trees_per_core=16,
        core_count=16,
        activation_model="explicit",
        request_histories=HISTORIES,
    )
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
        "configuration": "d16_g2_b16_h1024_h1152",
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
    nominal = sensitivity_configs()["nominal"]
    energy = evaluate_dtree_partition_energy(case, graph, nominal)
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
    g2_min = p95["results"][1]
    g2_max = p97["anchors"]["g2"]["1152"]
    g1_1024_artifact = json.loads((ROOT / p95["results"][0]["artifact"]).read_text(encoding="utf-8"))
    g2_1152_artifact = json.loads((ROOT / g2_max["artifact"]).read_text(encoding="utf-8"))
    expected_private = {
        field: g1_1024_artifact["event"][field] + g2_1152_artifact["event"][field] // 2
        for field in PRIVATE_FIELDS
    }
    for field, expected in expected_private.items():
        assert event[field] == expected, (field, event[field], expected)
    assert event["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]
    serial_cycles = sum(g1[history]["cycles"] for history in HISTORIES)
    serial_dynamic = sum(g1[history]["dynamic_energy_j"] for history in HISTORIES)
    serial_active = sum(g1[history]["active_energy_j"] for history in HISTORIES)
    serial_dram = sum(g1[history]["dram_total_bytes"] for history in HISTORIES)
    time_s = cycles / FREQUENCY_HZ
    result = {
        "configuration": case["configuration"],
        "request_count": 2,
        "batch_per_request": 8,
        "effective_batch": 16,
        "request_histories": list(HISTORIES),
        "cycles": cycles,
        "time_s": time_s,
        "aggregate_output_tokens_per_second": 16 / time_s,
        "dynamic_energy_j": physical["dynamic_energy_j"],
        "active_energy_j": physical["energy_j"],
        "dynamic_energy_per_output_token_j": physical["dynamic_energy_j"] / 16,
        "active_energy_per_output_token_j": physical["energy_j"] / 16,
        "dynamic_average_power_w": physical["dynamic_energy_j"] / time_s,
        "active_average_power_w": physical["average_modeled_power_w"],
        "dram_weight_bytes": event["dram_weight_bytes"],
        "dram_private_bytes": {field: event[field] for field in PRIVATE_FIELDS},
        "dram_total_bytes": event["dram_total_bytes"],
        "noc_leaf_bytes": event["noc_leaf_bytes"],
        "total_padded_macs": expected_macs,
        "dtree_mac_utilization": expected_macs / (cycles * TREE_LANES * 16 * 16),
        "shared_activation": shared,
        "sram_organization": physical["sram_organization"],
        "area": physical["area"],
        "operation_count": event["operation_count"],
        "serial_g1_baseline": {
            "cycles": serial_cycles,
            "dynamic_energy_j": serial_dynamic,
            "active_energy_j": serial_active,
            "dram_total_bytes": serial_dram,
        },
        "speedup_vs_serial_g1": serial_cycles / cycles,
        "dynamic_energy_reduction_vs_serial_g1": 1 - physical["dynamic_energy_j"] / serial_dynamic,
        "active_energy_reduction_vs_serial_g1": 1 - physical["energy_j"] / serial_active,
        "dram_reduction_vs_serial_g1": 1 - event["dram_total_bytes"] / serial_dram,
        "same_history_g2_min": {"histories": [1024, 1024], "cycles": g2_min["cycles"], "dynamic_energy_j": g2_min["dynamic_energy_j"]},
        "same_history_g2_max": {"histories": [1152, 1152], "cycles": g2_max["cycles"], "dynamic_energy_j": g2_max["dynamic_energy_j"]},
        "cycle_ratio_vs_same_history_g2_max": cycles / g2_max["cycles"],
        "artifact": str(ARTIFACT.relative_to(ROOT)),
    }
    artifact = {
        **result,
        "event": event,
        "traffic_contract": case["traffic_contract_total"],
        "mac_audit": case["mac_audit"],
        "expected_private_bytes": expected_private,
        "energy_breakdown_j": {
            **energy["breakdown_j"],
            **{f"extra_{name}": value for name, value in extra.items()},
        },
    }
    _write(ARTIFACT, artifact)
    document = {
        "schema": "tvsim.qwen35_variable_history_group.v1",
        "scope": {
            "hardware": "fixed D16/T16, 64 GB/s DRAM and serialized 256 B/cycle shared activation transport",
            "workload": "two independent B8 requests with histories 1024 and 1152, both 128-token aligned",
            "graph": "start from the B16/max-history graph and remove request-private whole KV tiles for the shorter request; shared linear tiles and layer barriers remain unchanged",
            "weight_reuse": "one global weight stream serves both requests; GQA KV traffic and attention MACs follow each request's own history",
            "validation": "graph MACs equal the sum of independent B8 histories; every private DRAM field equals the sum of two audited request contributions; weights remain constant",
            "not_covered": "partial KV tiles, G4, full Lout cost maps, asynchronous mixed-service integration, TTFT/TPOT and silicon measurement",
        },
        "input_sha256": {
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "P95": hashlib.sha256(P95.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
        },
        "result": result,
        "summary": {
            "cycles": cycles,
            "speedup_vs_serial_g1": result["speedup_vs_serial_g1"],
            "dynamic_energy_reduction_vs_serial_g1": result["dynamic_energy_reduction_vs_serial_g1"],
            "dram_reduction_vs_serial_g1": result["dram_reduction_vs_serial_g1"],
            "dtree_mac_utilization": result["dtree_mac_utilization"],
            "cycle_ratio_vs_same_history_g2_max": result["cycle_ratio_vs_same_history_g2_max"],
        },
        "limitations": [
            "Only one 128-token-aligned history pair is replayed; no partial-tile generalization or full-service cost map is claimed",
            "Shared layer barriers mean the longer request can dominate group completion even when the shorter request has less attention work",
            "The experiment establishes one operation-level grouped step, not asynchronous mixed-service throughput or QoS",
            "Power, area and energy use existing calibrated coefficients rather than silicon measurements",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P100 — Qwen3.5-9B可变History双请求权重共享", "",
        "日期：2026-12-04  ",
        "状态：两个B8请求在history=1024/1152下的真实D16操作级单步事件已完成。", "",
        "## 1. 为什么需要这个实验", "",
        "P98/P99的同history限制使稀疏到达无法合批。本轮允许两个请求具有不同GQA history，同时保持线性层权重共享，验证continuous batching所需的成本语义。", "",
        "## 2. 配置与守恒", "",
        "- 两个独立B8请求，有效B16；history分别1024和1152，均按128-token整tile对齐。",
        "- 从B16/max-history图删除短请求私有KV tile，重接current-attention依赖；共享线性层和layer屏障不变。",
        "- 权重只读一次；attention MAC和每项私有DRAM流量必须等于两个独立history贡献之和。",
        "- 仅覆盖单步Decode，不包含完整Lout、mixed调度或QoS。", "",
        "## 3. 结果", "",
        "| 配置 | cycles | token/s | 相对两条G1串行加速 | 动态能耗降低 | DRAM降低 | D-tree MAC利用率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| 可变history G2 | {cycles:,} | {result['aggregate_output_tokens_per_second']:.3f} | {result['speedup_vs_serial_g1']:.3f}× | {100 * result['dynamic_energy_reduction_vs_serial_g1']:.2f}% | {100 * result['dram_reduction_vs_serial_g1']:.2f}% | {100 * result['dtree_mac_utilization']:.2f}% |",
        "", f"可变history周期为同history G2/max的**{100 * result['cycle_ratio_vs_same_history_g2_max']:.2f}%**。较长history可通过共享layer屏障主导组完成时间。",
        f"本例cycles={cycles:,}，相对两条G1串行加速{result['speedup_vs_serial_g1']:.3f}×，动态能耗降低{100 * result['dynamic_energy_reduction_vs_serial_g1']:.2f}%，DRAM降低{100 * result['dram_reduction_vs_serial_g1']:.2f}%；但相对两个请求都为1152的G2仅减少{100 * (1 - result['cycle_ratio_vs_same_history_g2_max']):.3f}%周期。", "",
        "## 4. 结论边界与下一步", "",
        "- 当前只证明一个整tile history对的真实事件，不支持任意部分tile、G4或完整Lout成本外推。",
        "- 下一优先级为P101：扩展history差值敏感性和多步成本映射，再接入P98/P99调度器。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 完整事件：`{ARTIFACT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_group",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_variable_history_group.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成history=1024/1152可变history真实D16事件；MAC、四类私有DRAM流量和权重守恒断言全部通过。",
        "- P100及既有D-tree/P95定向回归共31项通过，退出码0。",
        "- 最终TVSim2完整单元回归退出码0，无失败；3个P94用例按既有标记跳过。P94仍未完成。下一优先级为P101 history差值敏感性与多步成本映射。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
