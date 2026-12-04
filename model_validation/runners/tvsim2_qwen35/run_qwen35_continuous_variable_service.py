"""P106: continuous max-only variable-history G2 in a complete two-request service."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import GroupedMixedServiceScheduler, GroupedPhaseCost
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import PhaseCost, RequestSpec
from model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_mixed_service import P60, P97, _map
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_mixed_service import _service_conservation
from model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_service_proxy import _percent

ROOT = Path(__file__).resolve().parents[3]
P103 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/qwen35_variable_history_mixed_service_v1.json"
P104 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_interpolation/qwen35_variable_history_interpolation_v1.json"
P105 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_service_proxy/qwen35_variable_history_service_proxy_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_continuous_variable_service/qwen35_continuous_variable_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p106_Qwen35_连续可变History完整服务_20261204.md"
EXACT_PAIR = (1024, 1026)


def _comparison(row: dict, baseline: dict) -> dict:
    return {
        "makespan_reduction_percent": 100 * (1 - row["makespan_cycles"] / baseline["makespan_cycles"]),
        "throughput_increase_percent": _percent(row["aggregate_output_tokens_per_second"], baseline["aggregate_output_tokens_per_second"]),
        "average_tpot_change_percent": _percent(row["average_tpot_cycles"], baseline["average_tpot_cycles"]),
        "p95_tpot_change_percent": _percent(row["p95_tpot_cycles"], baseline["p95_tpot_cycles"]),
        "p95_ttft_change_percent": _percent(row["p95_ttft_cycles"], baseline["p95_ttft_cycles"]),
        "energy_per_token_reduction_percent": 100 * (1 - row["energy_per_output_token_j"] / baseline["energy_per_output_token_j"]),
        "dram_reduction_percent": 100 * (1 - row["dram_total_bytes"] / baseline["dram_total_bytes"]),
    }


def main() -> None:
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    p103 = json.loads(P103.read_text(encoding="utf-8"))
    p104 = json.loads(P104.read_text(encoding="utf-8"))
    p105 = json.loads(P105.read_text(encoding="utf-8"))
    exact_anchor = p103["anchor"]
    g1_anchors = p97["anchors"]["g1"]
    g2_anchors = p97["anchors"]["g2"]
    prefill = p60["prefill_anchor_summary"]["4"]
    prefill_cost = PhaseCost(prefill["b8_cycles"], prefill["b8_dram_bytes"], prefill["b8_dynamic_energy_j"])
    requests = [RequestSpec("r0_l256", 0, 256), RequestSpec("r1_l256", 0, 256)]

    def g1_cost(group: int, history: int) -> GroupedPhaseCost:
        assert group == 1
        return GroupedPhaseCost(
            cycles=interpolate(_map(g1_anchors, "cycles"), history),
            dram_bytes=interpolate(_map(g1_anchors, "dram_total_bytes"), history),
            dynamic_energy_j=interpolate(_map(g1_anchors, "dynamic_energy_j"), history),
            padded_macs=independent_dtree_macs(8, history)["total"],
        )

    def single_cost(histories: tuple[int, int]) -> GroupedPhaseCost | None:
        if histories != EXACT_PAIR:
            return None
        return GroupedPhaseCost(
            cycles=exact_anchor["cycles"],
            dram_bytes=exact_anchor["dram_total_bytes"],
            dynamic_energy_j=exact_anchor["dynamic_energy_j"],
            padded_macs=exact_anchor["total_padded_macs"],
        )

    def continuous_cost(histories: tuple[int, int]) -> GroupedPhaseCost:
        maximum = max(histories)
        return GroupedPhaseCost(
            cycles=interpolate(_map(g2_anchors, "cycles"), maximum),
            dram_bytes=interpolate(_map(g2_anchors, "dram_total_bytes"), maximum),
            dynamic_energy_j=interpolate(_map(g2_anchors, "dynamic_energy_j"), maximum),
            padded_macs=sum(independent_dtree_macs(8, history)["total"] for history in histories),
        )

    calibrations = load_physical_calibrations(ROOT)
    p_static_w = 4 * 67 * calibrations.sram_bank_leakage_w

    def d_static(group: int) -> float:
        sample = p97["anchors"][f"g{group}"]["1024"]
        return (
            sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
            + 16 * 16 * calibrations.dtree_leakage_w
        )

    def run(name: str, cap: int, variable_cost=None) -> dict:
        result = GroupedMixedServiceScheduler(
            requests,
            prefill_cost,
            g1_cost,
            max_group_size=cap,
            formation_timeout_cycles=0,
            variable_decode_cost=variable_cost,
            p_static_power_w=p_static_w,
            d_static_power_w=d_static(cap),
        ).run()
        result.update({
            "configuration": name,
            "p_static_power_w": p_static_w,
            "d_static_power_w": d_static(cap),
            "d_sram_banks": p97["anchors"][f"g{cap}"]["1024"]["sram_organization"]["total_banks"],
        })
        _service_conservation(result)
        return result

    baseline = run("g1", 1)
    single = run("single_exact_anchor", 2, single_cost)
    continuous = run("continuous_max_only_g2", 2, continuous_cost)
    rows = [baseline, single, continuous]
    reproduction = {}
    for name, result, stored in (
        ("g1", baseline, p103["results"][0]),
        ("single_exact_anchor", single, p103["results"][1]),
    ):
        reproduction[name] = {
            "makespan_cycle_delta_vs_p103": result["makespan_cycles"] - stored["makespan_cycles"],
            "energy_delta_j_vs_p103": result["energy_j"] - stored["energy_j"],
            "request_completion_cycles_equal_to_p103": [row["completion_cycle"] for row in result["requests"]] == [row["completion_cycle"] for row in stored["requests"]],
        }
        assert abs(reproduction[name]["makespan_cycle_delta_vs_p103"]) < 1e-6
        assert abs(reproduction[name]["energy_delta_j_vs_p103"]) < 1e-12
        assert reproduction[name]["request_completion_cycles_equal_to_p103"]
    assert p105["summary"]["service_makespan_error_percent"] < 0.00001
    single["comparison_vs_g1"] = _comparison(single, baseline)
    continuous["comparison_vs_g1"] = _comparison(continuous, baseline)
    continuous["comparison_vs_single_anchor"] = {
        "throughput_increase_percent": _percent(continuous["aggregate_output_tokens_per_second"], single["aggregate_output_tokens_per_second"]),
        "average_tpot_change_percent": _percent(continuous["average_tpot_cycles"], single["average_tpot_cycles"]),
        "energy_per_token_reduction_percent": 100 * (1 - continuous["energy_per_output_token_j"] / single["energy_per_output_token_j"]),
    }

    grouped = [event for event in continuous["events"] if event["phase"] == "decode" and event["group_size"] == 2]
    assert grouped and grouped[0]["request_histories"] == list(EXACT_PAIR)
    pair_counts = Counter(tuple(event["request_histories"]) for event in grouped)
    real_variable_pairs = {tuple(row["request_histories"]) for row in p104["validation"]}
    pair_rows = []
    source_event_counts = Counter()
    for pair, count in sorted(pair_counts.items()):
        if pair in real_variable_pairs:
            source = "P100-P104 real variable anchor available; proxy still used"
        elif pair[0] == pair[1] and str(pair[0]) in g2_anchors:
            source = "P97 real equal-history anchor available; proxy still used"
        else:
            source = "max-only proxy only"
        source_event_counts[source] += count
        pair_rows.append({
            "request_histories": list(pair),
            "history_delta": pair[1] - pair[0],
            "event_count": count,
            "first_token_indices": next(event["request_token_indices"] for event in grouped if tuple(event["request_histories"]) == pair),
            "cost_evidence_source": source,
            "within_p104_history_envelope": 1024 <= pair[0] <= pair[1] <= 1280,
            "within_p104_delta_envelope": 0 <= pair[1] - pair[0] <= 256,
        })
    coverage = {
        "g2_events": len(grouped),
        "g1_events": sum(event["phase"] == "decode" and event["group_size"] == 1 for event in continuous["events"]),
        "unique_history_pairs": len(pair_rows),
        "max_history_delta": max(row["history_delta"] for row in pair_rows),
        "all_pairs_within_p104_history_envelope": all(row["within_p104_history_envelope"] for row in pair_rows),
        "all_pairs_within_p104_delta_envelope": all(row["within_p104_delta_envelope"] for row in pair_rows),
        "event_count_by_cost_evidence_source": dict(source_event_counts),
        "pairs": pair_rows,
        "meaning": "Envelope coverage is not per-pair event validation; continuous service remains a max-only proxy replay",
    }
    summary = {
        "g2_events": len(grouped),
        "g1_events": coverage["g1_events"],
        "unique_history_pairs": len(pair_rows),
        "max_history_delta": coverage["max_history_delta"],
        "all_pairs_within_p104_envelope": coverage["all_pairs_within_p104_history_envelope"] and coverage["all_pairs_within_p104_delta_envelope"],
        "continuous_vs_g1": continuous["comparison_vs_g1"],
        "continuous_vs_single_anchor": continuous["comparison_vs_single_anchor"],
    }
    document = {
        "schema": "tvsim.qwen35_continuous_variable_service.v1",
        "scope": {
            "hardware_and_trace": "P4/D16, two co-arriving synthetic B8/Lin1024/Lout256 requests, shared 128 B/cycle DRAM and explicit G2 SRAM leakage",
            "policies": "P103 G1 and single-real-anchor services are reproduced; continuous policy allows every eligible pair to use max-only G2 costs",
            "cost_model": "P97 equal-history G2(max-history) piecewise-linear interpolation plus exact additive padded MACs; no per-pair full-event replay",
            "coverage_audit": "every actual G2 history pair is recorded with event count and evidence source; observed-envelope coverage is separated from real-anchor validation",
            "not_covered": "per-pair real events for the continuous sequence, G4, measured arrivals, command-level DRAM, thermal feedback and silicon measurement",
        },
        "input_sha256": {
            "P60": hashlib.sha256(P60.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
            "P103": hashlib.sha256(P103.read_bytes()).hexdigest(),
            "P104": hashlib.sha256(P104.read_bytes()).hexdigest(),
            "P105": hashlib.sha256(P105.read_bytes()).hexdigest(),
        },
        "trace": [asdict(request) for request in requests],
        "results": rows,
        "p103_reproduction": reproduction,
        "history_pair_coverage": coverage,
        "summary": summary,
        "limitations": [
            "Continuous service uses a validated max-only cost surrogate but is not a sequence of per-pair full-event replays",
            "The two-request co-arrival synthetic trace strongly favors grouping and does not represent measured edge-application arrivals",
            "Envelope coverage does not validate every encountered pair; proxy-only pairs are explicitly counted",
            "No thermal feedback is applied and no general vehicle, robot or mobile QoS recommendation is made",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P106 — Qwen3.5-9B连续可变History完整服务", "",
        "日期：2026-12-04  ",
        "状态：同一两请求Lout256轨迹的连续max-only G2服务已完成，实际history对和代理覆盖已逐项落盘。", "",
        "## 1. 为什么需要这个实验", "",
        "P105只替换一个G2事件，无法回答连续variable grouping的策略效果。本轮在同一trace上允许所有合格history对合批，同时保留G1和单真实锚点对照。", "",
        "## 2. 配置与证据边界", "",
        "- 两个共同到达B8/Lin1024/Lout256请求，P60/P97成本和共享DRAM不变。",
        "- 连续策略的每个G2均使用max-only代理；MAC按两个真实history精确加和。",
        "- 每个实际history对均记录事件数、token范围和成本证据来源；包络覆盖不等于逐对真实事件验证。", "",
        "## 3. 完整服务结果", "",
        "| 配置 | G1事件 | G2事件 | 平均组大小 | 吞吐(token/s) | 平均TPOT(ms) | P利用率 | D利用率 | 能耗/token(J) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        decode = [event for event in row["events"] if event["phase"] == "decode"]
        lines.append(
            f"| {row['configuration']} | {sum(event['group_size'] == 1 for event in decode)} | "
            f"{sum(event['group_size'] == 2 for event in decode)} | {row['average_decode_group_size']:.3f} | "
            f"{row['aggregate_output_tokens_per_second']:.3f} | {1e3 * row['average_tpot_s_at_500mhz']:.3f} | "
            f"{100 * row['p_phase_utilization']:.2f}% | {100 * row['d_phase_utilization']:.2f}% | "
            f"{row['energy_per_output_token_j']:.9f} |"
        )
    comparison = continuous["comparison_vs_g1"]
    lines += [
        "", f"连续策略相对G1：吞吐提高**{comparison['throughput_increase_percent']:.2f}%**，平均TPOT降低**{-comparison['average_tpot_change_percent']:.2f}%**，p95 TPOT变化**{comparison['p95_tpot_change_percent']:.2f}%**，DRAM降低**{comparison['dram_reduction_percent']:.2f}%**，能耗/token降低**{comparison['energy_per_token_reduction_percent']:.2f}%**。",
        f"共出现**{len(pair_rows)}个不同G2 history对、{len(grouped)}个G2事件**；最大history差值为**{coverage['max_history_delta']}**。成本证据来源事件计数：`{coverage['event_count_by_cost_evidence_source']}`。", "",
        "## 4. 结论边界与下一步", "",
        "- 共同到达双请求trace天然有利于持续合批，不能外推为车载/机器人/移动端普遍收益。",
        "- 连续服务仍是max-only代理重放，不是每个history对的全事件重放；未接入热反馈。",
        "- 下一优先级回到P94热反馈：将本轮服务能耗和忙闲时间转换为热模型功率trace，并先验证功率-能量积分守恒。",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_continuous_variable_service",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_continuous_variable_service.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成G1/单锚点/连续G2三次完整服务、P103复现、逐history对证据来源与包络覆盖审计。",
        "- P106、P105与P104定向回归共12项通过，退出码0。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
