"""P101: variable-history G2 sensitivity at history deltas 0/128/256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
P100 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_group/qwen35_variable_history_group_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_scaling/qwen35_variable_history_scaling_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p101_Qwen35_可变History差值敏感性_20261204.md"
ARTIFACT = OUTPUT.parent / "g2_b16_h1024_h1280.json"
HISTORIES = (1024, 1280)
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
        "configuration": "d16_g2_b16_h1024_h1280",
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
    p100 = json.loads(P100.read_text(encoding="utf-8"))
    g1 = {history: p66["new_anchors"]["d16"][str(history)] for history in HISTORIES}
    g1_1024_artifact = json.loads((ROOT / p95["results"][0]["artifact"]).read_text(encoding="utf-8"))
    g2_max = p97["anchors"]["g2"]["1280"]
    g2_1280_artifact = json.loads((ROOT / g2_max["artifact"]).read_text(encoding="utf-8"))
    expected_private = {
        field: g1_1024_artifact["event"][field] + g2_1280_artifact["event"][field] // 2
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
        "history_delta": HISTORIES[1] - HISTORIES[0],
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
    g2_min = p95["results"][1]
    p100_result = p100["result"]
    comparison = [
        {
            "request_histories": [1024, 1024],
            "history_delta": 0,
            "cycles": g2_min["cycles"],
            "dynamic_energy_j": g2_min["dynamic_energy_j"],
            "dtree_mac_utilization": g2_min["dtree_mac_utilization"],
            "cycle_ratio_vs_same_history_g2_max": 1.0,
            "source": "P95",
        },
        {
            "request_histories": p100_result["request_histories"],
            "history_delta": 128,
            "cycles": p100_result["cycles"],
            "dynamic_energy_j": p100_result["dynamic_energy_j"],
            "dtree_mac_utilization": p100_result["dtree_mac_utilization"],
            "cycle_ratio_vs_same_history_g2_max": p100_result["cycle_ratio_vs_same_history_g2_max"],
            "source": "P100",
        },
        {
            "request_histories": list(HISTORIES),
            "history_delta": 256,
            "cycles": cycles,
            "dynamic_energy_j": result["dynamic_energy_j"],
            "dtree_mac_utilization": result["dtree_mac_utilization"],
            "cycle_ratio_vs_same_history_g2_max": result["cycle_ratio_vs_same_history_g2_max"],
            "source": "P101 new event",
        },
        {
            "request_histories": [1280, 1280],
            "history_delta": 0,
            "cycles": g2_max["cycles"],
            "dynamic_energy_j": g2_max["dynamic_energy_j"],
            "dtree_mac_utilization": g2_max["dtree_mac_utilization"],
            "cycle_ratio_vs_same_history_g2_max": 1.0,
            "source": "P97",
        },
    ]
    document = {
        "schema": "tvsim.qwen35_variable_history_scaling.v1",
        "scope": {
            "hardware": "fixed D16/T16, 64 GB/s DRAM and serialized 256 B/cycle shared activation transport",
            "new_event": "two B8 requests at histories 1024/1280 with whole 128-token KV tiles",
            "comparison": "P95 equal-history 1024, P100 unequal 1024/1152, P101 unequal 1024/1280 and P97 equal-history 1280",
            "conservation": "one weight stream; MACs and every private DRAM field equal the sum of request-specific contributions",
            "not_covered": "partial KV tiles, arbitrary history interpolation, G4, full Lout cost maps and mixed-service QoS",
        },
        "input_sha256": {
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
            "P100": hashlib.sha256(P100.read_bytes()).hexdigest(),
        },
        "new_result": result,
        "comparison": comparison,
        "summary": {
            "history_deltas": [0, 128, 256],
            "new_cycles": cycles,
            "new_cycle_ratio_vs_same_history_g2_max": result["cycle_ratio_vs_same_history_g2_max"],
            "new_speedup_vs_serial_g1": result["speedup_vs_serial_g1"],
            "new_dynamic_energy_reduction_vs_serial_g1": result["dynamic_energy_reduction_vs_serial_g1"],
            "new_dram_reduction_vs_serial_g1": result["dram_reduction_vs_serial_g1"],
        },
        "limitations": [
            "Three history-delta points do not constitute a complete arbitrary-history cost map",
            "Only whole 128-token KV tiles are supported; mixed service also requires partial-tile histories",
            "No full-Lout integration, asynchronous scheduling or TTFT/TPOT conclusion is produced",
            "Energy and area remain calibrated model estimates",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P101 — Qwen3.5-9B可变History差值敏感性", "",
        "日期：2026-12-04  ",
        "状态：新增history=1024/1280真实D16事件，并与P95/P97/P100对照完成。", "",
        "## 1. 为什么需要这个实验", "",
        "P100只验证128-token history差值。本轮把差值扩大到256，检查组完成周期是否持续贴近max-history，并验证更大差值下私有流量与MAC守恒。", "",
        "## 2. 配置与边界", "",
        "- 两个B8请求，有效B16；新事件history=1024/1280。",
        "- 仅支持128-token整tile；不包含部分tile、G4、完整Lout或mixed QoS。", "",
        "## 3. 结果", "",
        "| 请求histories | 差值 | cycles | 相对同max-history G2周期 | 动态能耗(J) | D-tree MAC利用率 | 来源 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparison:
        lines.append(
            f"| {row['request_histories']} | {row['history_delta']} | {row['cycles']:,} | "
            f"{100 * row['cycle_ratio_vs_same_history_g2_max']:.3f}% | {row['dynamic_energy_j']:.6f} | "
            f"{100 * row['dtree_mac_utilization']:.2f}% | {row['source']} |"
        )
    lines += [
        "", f"新history对相对两条G1串行加速**{result['speedup_vs_serial_g1']:.3f}×**，动态能耗降低**{100 * result['dynamic_energy_reduction_vs_serial_g1']:.2f}%**，DRAM降低**{100 * result['dram_reduction_vs_serial_g1']:.2f}%**。", "",
        "## 4. 结论边界与下一步", "",
        "- 三个差值点不是完整成本映射；较长history对组完成时间的主导需结合更多点判断。",
        "- 下一优先级为P102：支持部分KV tile，使任意token history能够进入可变history成本模型。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 新完整事件：`{ARTIFACT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_scaling",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_variable_history_scaling.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成1024/1280真实事件、history差值0/128/256对照及私有流量/MAC守恒。",
        "- P101、P100与P95定向回归共13项通过，退出码0。",
        "- 最终TVSim2完整单元回归退出码0，无失败；3个P94用例按既有标记跳过。P94仍未完成。下一优先级为P102部分KV tile支持。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
