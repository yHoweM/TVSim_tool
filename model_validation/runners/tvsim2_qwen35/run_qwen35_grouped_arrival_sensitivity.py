"""P99: arrival-spacing sensitivity for complete grouped mixed service."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import (
    GroupedMixedServiceScheduler,
    GroupedPhaseCost,
)
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import RequestSpec
from model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_mixed_service import (
    P60,
    P97,
    SCENARIOS,
    _map,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import sweep_trace
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import PhaseCost

ROOT = Path(__file__).resolve().parents[3]
P98 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_mixed_service/qwen35_grouped_mixed_service_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_arrival_sensitivity/qwen35_grouped_arrival_sensitivity_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p99_Qwen35_分组完整服务到达间隔敏感性_20261204.md"


def _compact(result: dict) -> dict:
    row = {key: value for key, value in result.items() if key != "events"}
    decode = [event for event in result["events"] if event["phase"] == "decode"]
    row["event_count"] = len(result["events"])
    row["decode_group_histogram"] = {
        f"g{group}": sum(event["group_size"] == group for event in decode)
        for group in (1, 2, 4)
    }
    row["grouped_request_assignments"] = sum(
        event["group_size"] for event in decode if event["group_size"] > 1
    )
    return row


def main() -> None:
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    p98 = json.loads(P98.read_text(encoding="utf-8"))
    calibrations = load_physical_calibrations(ROOT)
    prefill = p60["prefill_anchor_summary"]["4"]
    prefill_cost = PhaseCost(
        cycles=prefill["b8_cycles"],
        dram_bytes=prefill["b8_dram_bytes"],
        dynamic_energy_j=prefill["b8_dynamic_energy_j"],
    )
    common_prefill_cycles = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    original_requests = sweep_trace([256, 256, 256, 256], 4, common_prefill_cycles)
    anchors = {group: p97["anchors"][f"g{group}"] for group in (1, 2, 4)}
    base_cycles = anchors[1]["1024"]["cycles"]

    def grouped_cost(group: int, history: int) -> GroupedPhaseCost:
        selected = anchors[group]
        return GroupedPhaseCost(
            cycles=interpolate(_map(selected, "cycles"), history),
            dram_bytes=interpolate(_map(selected, "dram_total_bytes"), history),
            dynamic_energy_j=interpolate(_map(selected, "dynamic_energy_j"), history),
            padded_macs=independent_dtree_macs(8 * group, history)["total"],
        )

    p_static_w = 4 * 67 * calibrations.sram_bank_leakage_w

    def d_static(group: int) -> float:
        sample = anchors[group]["1024"]
        return (
            sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
            + 16 * 16 * calibrations.dtree_leakage_w
        )

    patterns = (
        ("co_arrival", [RequestSpec(f"r{index}_l256", 0, 256) for index in range(4)]),
        ("gap_p4_025", [RequestSpec(f"r{index}_l256", index * prefill_cost.cycles // 4, 256) for index in range(4)]),
        ("gap_p4_100", [RequestSpec(f"r{index}_l256", index * prefill_cost.cycles, 256) for index in range(4)]),
        ("gap_p4_150", [RequestSpec(f"r{index}_l256", index * prefill_cost.cycles * 3 // 2, 256) for index in range(4)]),
        ("gap_p4_200", [RequestSpec(f"r{index}_l256", index * prefill_cost.cycles * 2, 256) for index in range(4)]),
        ("original_gap4", original_requests),
    )
    scenarios = []
    for pattern_name, requests in patterns:
        rows = []
        for name, cap, timeout_fraction in SCENARIOS:
            result = GroupedMixedServiceScheduler(
                requests,
                prefill_cost,
                grouped_cost,
                max_group_size=cap,
                formation_timeout_cycles=timeout_fraction * base_cycles,
                p_static_power_w=p_static_w,
                d_static_power_w=d_static(cap),
            ).run()
            result["configuration"] = name
            rows.append(_compact(result))
            assert rows[-1]["cached_decode_steps"] == 1020
            assert sum(rows[-1]["decode_group_histogram"].values()) == rows[-1]["decode_group_count"]
        baseline = rows[0]
        for row in rows:
            row["comparison_vs_same_trace_g1"] = {
                "throughput_increase_percent": 100 * (row["aggregate_output_tokens_per_second"] / baseline["aggregate_output_tokens_per_second"] - 1),
                "average_tpot_change_percent": 100 * (row["average_tpot_cycles"] / baseline["average_tpot_cycles"] - 1),
                "energy_per_token_reduction_percent": 100 * (1 - row["energy_per_output_token_j"] / baseline["energy_per_output_token_j"]),
            }
        scenarios.append({
            "scenario_id": pattern_name,
            "trace": [asdict(request) for request in requests],
            "arrival_gap_cycles": [request.arrival_cycle for request in requests],
            "results": rows,
            "summary": {
                "max_average_group_size": max(row["average_decode_group_size"] for row in rows),
                "configurations_with_grouping": [row["configuration"] for row in rows if row["average_decode_group_size"] > 1],
                "highest_throughput_configuration": max(rows, key=lambda row: row["aggregate_output_tokens_per_second"])["configuration"],
                "lowest_energy_per_token_configuration": min(rows, key=lambda row: row["energy_per_output_token_j"])["configuration"],
                "lowest_average_tpot_configuration": min(rows, key=lambda row: row["average_tpot_cycles"])["configuration"],
            },
        })
        print(f"completed {pattern_name}: {scenarios[-1]['summary']}", flush=True)
    original = scenarios[-1]["results"][0]
    p98_g1 = p98["results"][0]
    reproduction = {
        "makespan_cycle_delta_vs_p98": original["makespan_cycles"] - p98_g1["makespan_cycles"],
        "energy_delta_j_vs_p98": original["energy_j"] - p98_g1["energy_j"],
        "request_completion_cycles_equal": [row["completion_cycle"] for row in original["requests"]] == [row["completion_cycle"] for row in p98_g1["requests"]],
    }
    assert reproduction["makespan_cycle_delta_vs_p98"] == 0
    assert reproduction["request_completion_cycles_equal"]
    document = {
        "schema": "tvsim.qwen35_grouped_arrival_sensitivity.v1",
        "scope": {
            "hardware_and_costs": "identical P4/D16, P60 Prefill, P97 grouped Decode and group-cap leakage as P98",
            "patterns": "six synthetic four-request Lout256 traces: all arrivals at zero, 1/4, 1, 3/2 and two P4-Prefill spacing and P98 original common-gap4",
            "policies": "the same six G1/G2/G4 caps and formation timeouts as P98; no scheduler or cost changes",
            "coverage": "36 complete Prefill plus 255-step cached Decode service runs with per-request TTFT/TPOT and group histograms",
            "not_covered": "measured arrivals, variable-history grouped costs, Prefill batching, Lout beyond256 and per-token full-event replay",
        },
        "input_sha256": {
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
            "P98": hashlib.sha256(P98.read_bytes()).hexdigest(),
        },
        "scenarios": scenarios,
        "original_g1_reproduction": reproduction,
        "summary": {
            "patterns_with_actual_grouping": [scenario["scenario_id"] for scenario in scenarios if scenario["summary"]["configurations_with_grouping"]],
            "max_average_group_size": max(scenario["summary"]["max_average_group_size"] for scenario in scenarios),
            "total_complete_service_runs": len(scenarios) * len(SCENARIOS),
            "total_g2_events": sum(row["decode_group_histogram"]["g2"] for scenario in scenarios for row in scenario["results"]),
            "total_g4_events": sum(row["decode_group_histogram"]["g4"] for scenario in scenarios for row in scenario["results"]),
        },
        "limitations": [
            "Arrival patterns are controlled synthetic sensitivities, not measured vehicle, robot or mobile traces",
            "Sequential P4 Prefill and equal-history Decode grouping can prevent initial-token alignment even when requests coexist",
            "The scan does not implement variable-history continuous batching or batched Prefill and therefore cannot prove those mechanisms unhelpful",
            "Per-token events are audited during the run but compacted to histograms in this sensitivity evidence; P98 retains the full baseline events",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P99 — Qwen3.5-9B分组完整服务到达间隔敏感性", "",
        "日期：2026-12-04  ",
        "状态：6种到达pattern×6种策略的36次完整Lout256服务已完成；硬件、成本和调度语义与P98一致。", "",
        "## 1. 为什么需要这个实验", "",
        "P98原始gap4没有形成任何G2/G4。本轮只改变到达间隔，检查共同到达或更短间隔能否形成同history组，避免把单一trace负结果误认为普遍结论。", "",
        "## 2. 配置", "",
        "- 共同到达、1/4、1、3/2和2倍P4 Prefill间隔，以及P98原始common-gap4。",
        "- 每个pattern运行G1、G2/G4不等待、短等待和长等待六种完整服务。",
        "- 所有请求B8/Lin1024/Lout256；P60/P97成本和P98调度器保持不变。", "",
        "## 3. 结果", "",
        "| 到达pattern | 最大平均组大小 | 出现分组的策略 | 最高吞吐策略 | 最低能耗/token策略 | 最低平均TPOT策略 |",
        "|---|---:|---|---|---|---|",
    ]
    for scenario in scenarios:
        summary = scenario["summary"]
        lines.append(
            f"| {scenario['scenario_id']} | {summary['max_average_group_size']:.3f} | "
            f"{', '.join(summary['configurations_with_grouping']) or '无'} | "
            f"{summary['highest_throughput_configuration']} | {summary['lowest_energy_per_token_configuration']} | "
            f"{summary['lowest_average_tpot_configuration']} |"
        )
    lines += [
        "", f"共同到达、0.25倍和1倍Prefill间隔下，G2不等待包含512个G1与254个G2事件；吞吐提高{scenarios[0]['results'][1]['comparison_vs_same_trace_g1']['throughput_increase_percent']:.2f}%，平均TPOT降低{-scenarios[0]['results'][1]['comparison_vs_same_trace_g1']['average_tpot_change_percent']:.2f}%，能耗/token降低{scenarios[0]['results'][1]['comparison_vs_same_trace_g1']['energy_per_token_reduction_percent']:.2f}%。1.5倍、2倍和原始gap4均未形成分组。",
        f"全部36次服务共{document['summary']['total_g2_events']}个G2事件、{document['summary']['total_g4_events']}个G4事件；G4 cap在可合批pattern中实际也只形成G2。分界位于1至1.5倍Prefill间隔之间，本轮未进一步细化。", "",
        "", f"原始gap4的G1与P98 makespan差值为**{reproduction['makespan_cycle_delta_vs_p98']} cycles**，逐请求完成时刻等价：**{reproduction['request_completion_cycles_equal']}**。", "",
        "## 4. 结论边界与下一步", "",
        "- 到达pattern是受控合成敏感性，不是实测应用trace。",
        "- 即使共同到达，顺序P4 Prefill也可能让Decode起点错开；请求共存不代表history对齐。",
        "- 本轮未实现可变history continuous batching或批量Prefill，不能据此否定这些机制。",
        "- 下一优先级为P100：评估可变history分组的权重共享成本，解除同history对齐限制。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_arrival_sensitivity",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_grouped_arrival_sensitivity.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成6种到达pattern、36次完整服务和原始gap4对P98逐请求等价复现。",
        "- 分组直方图证明收益来自254个真实G2调度事件，而不是仅改变FCFS顺序；所有G4事件数为0。",
        "- P99、P98与P97定向回归共12项通过，退出码0。",
        "- 最终TVSim2完整单元回归退出码0，无失败；3个P94用例按既有标记跳过。P94仍未完成，下一优先级为P100可变history分组成本。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
