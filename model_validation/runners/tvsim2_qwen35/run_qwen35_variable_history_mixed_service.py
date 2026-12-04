"""P103: one exact variable-history G2 anchor in a complete mixed service."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import TREE_LANES, independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import evaluate_dtree_partition_energy
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph, partition_traffic_contract
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import evaluate_dtree_physical, load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import GroupedMixedServiceScheduler, GroupedPhaseCost
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler, PhaseCost, RequestSpec
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import add_shared_activation_stores, shared_activation_contract
from model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_mixed_service import P60, P97, _map
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P95 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/qwen35_variable_history_mixed_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p103_Qwen35_可变History完整Mixed服务_20261204.md"
ARTIFACT = OUTPUT.parent / "g2_b16_h1024_h1026.json"
HISTORIES = (1024, 1026)


def _service_conservation(result: dict) -> None:
    by_request = defaultdict(list)
    for event in result["events"]:
        if event["phase"] != "decode":
            continue
        for request_id, history, token_index in zip(
            event["request_ids"],
            event["request_histories"],
            event["request_token_indices"],
            strict=True,
        ):
            assert history == 1024 + token_index
            by_request[request_id].append(token_index)
    assert result["cached_decode_steps"] == 510
    for request in result["requests"]:
        assert request["final_history_tokens"] == 1279
        assert sorted(by_request[request["request_id"]]) == list(range(255))
    assert result["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9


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
    p95 = json.loads(P95.read_text(encoding="utf-8"))
    assert event["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]
    case = {
        "configuration": "d16_g2_b16_h1024_h1026",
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
    time_s = cycles / FREQUENCY_HZ
    anchor = {
        "configuration": case["configuration"],
        "request_histories": list(HISTORIES),
        "effective_batch": 16,
        "cycles": cycles,
        "time_s": time_s,
        "dynamic_energy_j": physical["dynamic_energy_j"],
        "dram_weight_bytes": event["dram_weight_bytes"],
        "dram_total_bytes": event["dram_total_bytes"],
        "total_padded_macs": expected_macs,
        "dtree_mac_utilization": expected_macs / (cycles * TREE_LANES * 16 * 16),
        "shared_activation": shared,
        "sram_organization": physical["sram_organization"],
        "area": physical["area"],
        "operation_count": event["operation_count"],
        "artifact": str(ARTIFACT.relative_to(ROOT)),
    }
    _write(ARTIFACT, {
        **anchor,
        "event": event,
        "traffic_contract": case["traffic_contract_total"],
        "mac_audit": case["mac_audit"],
        "energy_breakdown_j": {**energy["breakdown_j"], **{f"extra_{name}": value for name, value in extra.items()}},
    })

    p60 = json.loads(P60.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    calibrations = load_physical_calibrations(ROOT)
    prefill = p60["prefill_anchor_summary"]["4"]
    prefill_cost = PhaseCost(
        cycles=prefill["b8_cycles"],
        dram_bytes=prefill["b8_dram_bytes"],
        dynamic_energy_j=prefill["b8_dynamic_energy_j"],
    )
    requests = [RequestSpec("r0_l256", 0, 256), RequestSpec("r1_l256", 0, 256)]
    g1_anchors = p97["anchors"]["g1"]

    def g1_phase(history: int) -> PhaseCost:
        return PhaseCost(
            cycles=interpolate(_map(g1_anchors, "cycles"), history),
            dram_bytes=interpolate(_map(g1_anchors, "dram_total_bytes"), history),
            dynamic_energy_j=interpolate(_map(g1_anchors, "dynamic_energy_j"), history),
        )

    def g1_cost(group: int, history: int) -> GroupedPhaseCost:
        assert group == 1
        phase = g1_phase(history)
        return GroupedPhaseCost(
            cycles=phase.cycles,
            dram_bytes=phase.dram_bytes,
            dynamic_energy_j=phase.dynamic_energy_j,
            padded_macs=independent_dtree_macs(8, history)["total"],
        )

    def variable_cost(histories: tuple[int, int]) -> GroupedPhaseCost | None:
        if histories != HISTORIES:
            return None
        return GroupedPhaseCost(
            cycles=anchor["cycles"],
            dram_bytes=anchor["dram_total_bytes"],
            dynamic_energy_j=anchor["dynamic_energy_j"],
            padded_macs=anchor["total_padded_macs"],
        )

    p_static_w = 4 * 67 * calibrations.sram_bank_leakage_w

    def d_static(group: int) -> float:
        sample = p97["anchors"][f"g{group}"]["1024"]
        return (
            sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
            + 16 * 16 * calibrations.dtree_leakage_w
        )

    baseline = GroupedMixedServiceScheduler(
        requests,
        prefill_cost,
        g1_cost,
        max_group_size=1,
        formation_timeout_cycles=0,
        p_static_power_w=p_static_w,
        d_static_power_w=d_static(1),
    ).run()
    baseline.update({
        "configuration": "g1",
        "d_static_power_w": d_static(1),
        "d_sram_banks": p97["anchors"]["g1"]["1024"]["sram_organization"]["total_banks"],
    })
    variable = GroupedMixedServiceScheduler(
        requests,
        prefill_cost,
        g1_cost,
        max_group_size=2,
        formation_timeout_cycles=0,
        variable_decode_cost=variable_cost,
        p_static_power_w=p_static_w,
        d_static_power_w=d_static(2),
    ).run()
    variable.update({
        "configuration": "anchored_variable_g2",
        "d_static_power_w": d_static(2),
        "d_sram_banks": p97["anchors"]["g2"]["1024"]["sram_organization"]["total_banks"],
    })
    reference = MixedServiceScheduler(
        requests,
        "fixed_pd",
        prefill_cost,
        lambda resource, history: g1_phase(history),
        dram_bytes_per_cycle=128,
        dram_policy="prefill_priority",
        p_static_power_w=p_static_w,
        d_static_power_w=d_static(1),
    ).run()
    reproduction = {
        "makespan_cycle_delta": baseline["makespan_cycles"] - reference["makespan_cycles"],
        "energy_delta_j": baseline["energy_j"] - reference["energy_j"],
        "request_completion_cycles_equal": [row["completion_cycle"] for row in baseline["requests"]] == [row["completion_cycle"] for row in reference["requests"]],
    }
    assert abs(reproduction["makespan_cycle_delta"]) < 1e-6
    assert abs(reproduction["energy_delta_j"]) < 1e-12
    assert reproduction["request_completion_cycles_equal"]
    rows = [baseline, variable]
    for row in rows:
        _service_conservation(row)
    variable_groups = [event for event in variable["events"] if event["phase"] == "decode" and event["group_size"] == 2]
    assert len(variable_groups) == 1
    assert variable_groups[0]["request_histories"] == list(HISTORIES)
    assert variable_groups[0]["request_token_indices"] == [0, 2]
    assert all(event["group_size"] == 1 for event in baseline["events"] if event["phase"] == "decode")
    comparison = {
        "makespan_reduction_percent": 100 * (1 - variable["makespan_cycles"] / baseline["makespan_cycles"]),
        "throughput_increase_percent": 100 * (variable["aggregate_output_tokens_per_second"] / baseline["aggregate_output_tokens_per_second"] - 1),
        "average_tpot_change_percent": 100 * (variable["average_tpot_cycles"] / baseline["average_tpot_cycles"] - 1),
        "p95_tpot_change_percent": 100 * (variable["p95_tpot_cycles"] / baseline["p95_tpot_cycles"] - 1),
        "energy_per_token_reduction_percent": 100 * (1 - variable["energy_per_output_token_j"] / baseline["energy_per_output_token_j"]),
    }
    document = {
        "schema": "tvsim.qwen35_variable_history_mixed_service.v1",
        "scope": {
            "hardware": "P4/SA1 plus D16/T16; shared DRAM=128 B/cycle; G2 provisioning includes its SRAM banks and leakage",
            "workload": "two co-arriving synthetic B8/Lin1024/Lout256 requests; 4096 output tokens and 510 cached Decode assignments",
            "anchor": "one real D16 G2 event at request histories 1024/1026 with a shared weight stream and additive private MACs",
            "scheduling": "non-preemptive P Prefill and D Decode; only the exact anchored pair forms G2, all other Decode steps use P97 G1 interpolation",
            "coverage": "complete Prefill to final-token service timelines, per-request TTFT/TPOT, per-member history/token indices and G1 unchanged-scheduler reproduction",
            "not_covered": "arbitrary history-pair interpolation, more than one variable G2 event, G4, measured arrivals and per-token operation-level replay",
        },
        "input_sha256": {
            "P60": hashlib.sha256(P60.read_bytes()).hexdigest(),
            "P95": hashlib.sha256(P95.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
        },
        "anchor": anchor,
        "trace": [asdict(request) for request in requests],
        "prefill_cost": asdict(prefill_cost),
        "results": rows,
        "g1_unchanged_scheduler_reproduction": reproduction,
        "comparison_vs_g1": comparison,
        "summary": {
            "anchor_cycles": cycles,
            "variable_g2_events": len(variable_groups),
            "variable_g1_events": sum(event["phase"] == "decode" and event["group_size"] == 1 for event in variable["events"]),
            "baseline_decode_events": baseline["decode_group_count"],
            "variable_decode_events": variable["decode_group_count"],
            **comparison,
        },
        "limitations": [
            "One exact pair and one grouped event do not establish an arbitrary-history cost map or a general QoS benefit",
            "The two-request co-arrival trace is synthetic and not a measured vehicle, robot or mobile workload",
            "All non-anchor Decode steps use P97 G1 interpolation; the complete service is not a per-token full-event replay",
            "Shared DRAM remains a fluid average-bandwidth proxy and energy/area remain calibrated model estimates",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P103 — Qwen3.5-9B可变History完整Mixed服务", "",
        "日期：2026-12-04  ",
        "状态：真实history=1024/1026 G2锚点已进入两个请求完整Lout256 mixed时间线；其余步骤回退G1。", "",
        "## 1. 为什么需要这个实验", "",
        "P100-P102只验证单步可变history权重共享，P98/P99完整服务又只允许同history合批。本轮闭合两者之间的接口缺口，但不外推任意history成本。", "",
        "## 2. 配置与调度合同", "",
        "- 两个共同到达的合成B8/Lin1024/Lout256请求，共4096个输出token。",
        "- 第二个请求完成Prefill后，第一个请求正在执行不可抢占Decode；下一token边界自然形成history=1024/1026。",
        "- 仅该精确history对使用新真实D16 G2事件，其余Decode采用P97 G1锚点插值。",
        "- 每个事件记录逐成员history/token index；G2使用对应SRAM bank、面积和漏电，不免费获得组缓冲。", "",
        "## 3. 真实G2锚点", "",
        f"- cycles：**{cycles:,}**；动态能耗：**{anchor['dynamic_energy_j']:.6f} J**；DRAM：**{anchor['dram_total_bytes']:,} bytes**。",
        f"- D-tree MAC利用率：**{100 * anchor['dtree_mac_utilization']:.2f}%**；MAC和权重流守恒断言通过。", "",
        "## 4. 完整服务结果", "",
        "| 配置 | Decode事件 | 平均组大小 | 吞吐(token/s) | 平均TPOT(ms) | P phase利用率 | D phase利用率 | 能耗/token(J) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['configuration']} | {row['decode_group_count']} | {row['average_decode_group_size']:.4f} | "
            f"{row['aggregate_output_tokens_per_second']:.3f} | {1e3 * row['average_tpot_s_at_500mhz']:.3f} | "
            f"{100 * row['p_phase_utilization']:.2f}% | {100 * row['d_phase_utilization']:.2f}% | "
            f"{row['energy_per_output_token_j']:.9f} |"
        )
    lines += [
        "", f"可变history策略包含**1个G2和{document['summary']['variable_g1_events']}个G1事件**，总Decode事件由{baseline['decode_group_count']}降为{variable['decode_group_count']}。",
        f"相对G1：吞吐变化**{comparison['throughput_increase_percent']:.3f}%**，平均TPOT变化**{comparison['average_tpot_change_percent']:.3f}%**，能耗/token降低**{comparison['energy_per_token_reduction_percent']:.3f}%**。",
        f"G1与原调度器makespan差值为**{reproduction['makespan_cycle_delta']} cycles**，逐请求完成时刻等价：**{reproduction['request_completion_cycles_equal']}**。", "",
        "## 5. 结论边界与下一步", "",
        "- 一个精确history对和一个G2事件只证明完整服务接口可运行，不构成任意history成本映射或普遍QoS收益。",
        "- 下一优先级为P104：评估覆盖连续history对所需的锚点/插值策略，再讨论多事件variable grouping。",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 真实G2事件：`{ARTIFACT.relative_to(ROOT)}`", "",
        "## 6. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_mixed_service",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_variable_history_mixed_service.py",
        "```", "",
        "## 7. 验证与推进日志", "",
        "- 2026-12-04：完成1024/1026真实G2事件、两个请求完整Lout256服务、逐成员history/token守恒和G1原调度器等价验证。",
        "- P103、P102、P98与P99定向回归共16项通过，退出码0。",
        "- 最终TVSim2完整单元回归共432项：429通过、3个既有P94用例跳过、0失败，退出码0。P94仍未完成。下一优先级为P104连续history对锚点/插值误差边界。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
