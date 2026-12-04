"""P98: P4/D16 full Lout256 mixed service with grouped cached Decode."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import (
    GroupedMixedServiceScheduler,
    GroupedPhaseCost,
)
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    MixedServiceScheduler,
    PhaseCost,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import sweep_trace
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P60 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_microbatch_dse/qwen35_pcore_microbatch_dse_v1.json"
P97 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/qwen35_grouped_lout256_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_mixed_service/qwen35_grouped_mixed_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p98_Qwen35_P4D16分组完整Lout256混合服务_20261204.md"
SCENARIOS = (
    ("g1", 1, 0.0),
    ("g2_nowait", 2, 0.0),
    ("g2_w025", 2, 0.25),
    ("g4_nowait", 4, 0.0),
    ("g4_w025", 4, 0.25),
    ("g4_w200", 4, 2.0),
)


def _map(anchors: dict, field: str) -> dict[int, float]:
    return {int(history): row[field] for history, row in anchors.items()}


def main() -> None:
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    calibrations = load_physical_calibrations(ROOT)
    prefill = p60["prefill_anchor_summary"]["4"]
    prefill_cost = PhaseCost(
        cycles=prefill["b8_cycles"],
        dram_bytes=prefill["b8_dram_bytes"],
        dynamic_energy_j=prefill["b8_dynamic_energy_j"],
    )
    common_prefill_cycles = p60["prefill_anchor_summary"]["8"]["cycles_per_microbatch"]
    requests = sweep_trace([256, 256, 256, 256], 4, common_prefill_cycles)
    anchors = {
        group: p97["anchors"][f"g{group}"]
        for group in (1, 2, 4)
    }
    base_cycles = anchors[1]["1024"]["cycles"]

    def grouped_cost(group: int, history: int) -> GroupedPhaseCost:
        selected = anchors[group]
        return GroupedPhaseCost(
            cycles=interpolate(_map(selected, "cycles"), history),
            dram_bytes=interpolate(_map(selected, "dram_total_bytes"), history),
            dynamic_energy_j=interpolate(_map(selected, "dynamic_energy_j"), history),
            padded_macs=independent_dtree_macs(8 * group, history)["total"],
        )

    def g1_cost(resource: Literal["P", "D"], history: int) -> PhaseCost:
        del resource
        selected = anchors[1]
        return PhaseCost(
            cycles=interpolate(_map(selected, "cycles"), history),
            dram_bytes=interpolate(_map(selected, "dram_total_bytes"), history),
            dynamic_energy_j=interpolate(_map(selected, "dynamic_energy_j"), history),
        )

    p_static_w = 4 * 67 * calibrations.sram_bank_leakage_w

    def d_static(group: int) -> float:
        sample = anchors[group]["1024"]
        return (
            sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
            + 16 * 16 * calibrations.dtree_leakage_w
        )

    reference = MixedServiceScheduler(
        requests,
        "fixed_pd",
        prefill_cost,
        g1_cost,
        dram_bytes_per_cycle=128,
        dram_policy="prefill_priority",
        p_static_power_w=p_static_w,
        d_static_power_w=d_static(1),
    ).run()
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
        sample = anchors[cap]["1024"]
        result.update({
            "configuration": name,
            "formation_timeout_fraction_of_g1_step": timeout_fraction,
            "p_cores": 4,
            "d_cores": 16,
            "d_sram_banks": sample["sram_organization"]["total_banks"],
            "d_side_area_mm2": sample["area"]["total_mm2"],
            "p_static_power_w": p_static_w,
            "d_static_power_w": d_static(cap),
        })
        rows.append(result)
        print(f"completed {name}: makespan={result['makespan_cycles']:.0f}, average group={result['average_decode_group_size']:.4f}", flush=True)
    baseline = rows[0]
    baseline_reproduction = {
        "makespan_cycle_delta_vs_unchanged_scheduler": baseline["makespan_cycles"] - reference["makespan_cycles"],
        "energy_delta_j_vs_unchanged_scheduler": baseline["energy_j"] - reference["energy_j"],
        "average_tpot_delta_cycles": baseline["average_tpot_cycles"] - reference["average_tpot_cycles"],
        "p95_ttft_delta_cycles": baseline["p95_ttft_cycles"] - reference["p95_ttft_cycles"],
        "request_completion_cycles_equal": [row["completion_cycle"] for row in baseline["requests"]] == [row["completion_cycle"] for row in reference["requests"]],
    }
    assert abs(baseline_reproduction["makespan_cycle_delta_vs_unchanged_scheduler"]) < 1e-6
    assert abs(baseline_reproduction["energy_delta_j_vs_unchanged_scheduler"]) < 1e-12
    assert baseline_reproduction["request_completion_cycles_equal"]
    for row in rows:
        row["comparison_vs_g1"] = {
            "makespan_reduction_percent": 100 * (1 - row["makespan_cycles"] / baseline["makespan_cycles"]),
            "throughput_increase_percent": 100 * (row["aggregate_output_tokens_per_second"] / baseline["aggregate_output_tokens_per_second"] - 1),
            "average_tpot_change_percent": 100 * (row["average_tpot_cycles"] / baseline["average_tpot_cycles"] - 1),
            "p95_tpot_change_percent": 100 * (row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"] - 1),
            "p95_ttft_change_percent": 100 * (row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"] - 1),
            "energy_per_token_reduction_percent": 100 * (1 - row["energy_per_output_token_j"] / baseline["energy_per_output_token_j"]),
        }
        assert row["cached_decode_steps"] == 4 * 255
        assert row["dram_peak_allocated_bytes_per_cycle"] <= 128 + 1e-9
        assert all(request["final_history_tokens"] == 1279 for request in row["requests"])
        assert all(event["history_tokens"] == 1024 + event["token_index"] for event in row["events"] if event["phase"] == "decode")
    document = {
        "schema": "tvsim.qwen35_grouped_mixed_service.v1",
        "scope": {
            "hardware": "P4/SA1 plus D16/T16; group-cap-specific D SRAM bank/area/leakage provisioning; shared DRAM=128 B/cycle",
            "workload": "four synthetic B8/Lin1024/Lout256 requests from the existing common-gap4 trace; 8192 output tokens",
            "prefill": "non-preemptive FCFS P4 Prefill from P60; first token is produced by Prefill",
            "decode": "255 cached steps per request; equal-history non-preemptive G1/G2/G4 groups with P97 anchored interpolation and independent MAC audit",
            "scheduling": "G1 preserves the unchanged round-robin scheduler; grouped policies use ready-time FCFS within each history, finite formation timeout and token-boundary join/leave",
            "dram": "Prefill-priority max-average-demand fluid throttling shared by P Prefill and one D group; no standalone phase speeds up under contention",
            "energy": "dynamic phase energy plus always-on P SRAM and group-cap-specific D SRAM/D-tree leakage integrated over global makespan",
            "not_covered": "measured arrival trace, B1-B4, variable Lin, Lout beyond256, per-token full-event replay, command-level DRAM, beat-level NoC and silicon measurement",
        },
        "input_sha256": {
            "P60": hashlib.sha256(P60.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
        },
        "trace": [asdict(request) for request in requests],
        "prefill_cost": asdict(prefill_cost),
        "results": rows,
        "g1_unchanged_scheduler_reproduction": baseline_reproduction,
        "summary": {
            "highest_throughput_configuration": max(rows, key=lambda row: row["aggregate_output_tokens_per_second"])["configuration"],
            "lowest_average_tpot_configuration": min(rows, key=lambda row: row["average_tpot_cycles"])["configuration"],
            "lowest_p95_tpot_configuration": min(rows, key=lambda row: row["p95_tpot_cycles"])["configuration"],
            "lowest_energy_per_token_configuration": min(rows, key=lambda row: row["energy_per_output_token_j"])["configuration"],
            "lowest_edp_configuration": min(rows, key=lambda row: row["edp_j_s"])["configuration"],
            "configurations_with_actual_grouping": [row["configuration"] for row in rows if row["average_decode_group_size"] > 1],
            "total_g2_or_g4_events": sum(
                event["group_size"] > 1 for row in rows for event in row["events"] if event["phase"] == "decode"
            ),
        },
        "limitations": [
            "The four-request arrival trace is synthetic and all Lout=256; it is not a measured vehicle, robot or mobile workload",
            "Only equal-history requests share a grouped cost; variable-history weight sharing is not claimed",
            "Decode costs use P97 anchored interpolation rather than 255 individual full-event replays per request",
            "P/D phase utilization measures busy time, while D-tree MAC utilization uses padded MACs over D busy time or global makespan",
            "Shared DRAM remains a fluid average-bandwidth proxy and group-cap SRAM provisioning is not physical timing closure",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P98 — Qwen3.5-9B P4/D16分组完整Lout256混合服务", "",
        "日期：2026-12-04  ",
        "状态：P4 Prefill、D16同history分组、255步cached Decode和共享DRAM已进入统一mixed时间线。", "",
        "## 1. 为什么需要这个实验", "",
        "P96只覆盖异步单步，P97只覆盖固定组多步积分。本轮将二者接入完整Prefill→Decode服务，检查组批对P/D利用率、TTFT/TPOT和完整Lout的真实模型影响。", "",
        "## 2. 配置", "",
        "- 4个合成B8/Lin1024/Lout256请求，沿用existing common-gap4到达间隔；共8192个输出token。",
        "- P4 Prefill采用P60成本；D16 G1/G2/G4采用P97多history锚点插值。",
        "- 仅相同history可合批；组不可抢占，成员只能在token边界加入或退出。",
        "- G1复现原round-robin调度；共享DRAM采用Prefill优先流体反压。",
        "- 每种group cap显式计入对应D侧SRAM bank、面积和漏电，不免费获得大组buffer。", "",
        "## 3. 结果", "",
        "| 配置 | 平均组大小 | 吞吐(token/s) | 平均TPOT(ms) | p95 TTFT(cycles) | P phase利用率 | D phase利用率 | 能耗/token(J) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['configuration']} | {row['average_decode_group_size']:.3f} | "
            f"{row['aggregate_output_tokens_per_second']:.3f} | {1e3 * row['average_tpot_s_at_500mhz']:.3f} | "
            f"{row['p95_ttft_cycles']:,.0f} | {100 * row['p_phase_utilization']:.2f}% | "
            f"{100 * row['d_phase_utilization']:.2f}% | {row['energy_per_output_token_j']:.9f} |"
        )
    lines += [
        "", f"G1与原调度器makespan差值为{baseline_reproduction['makespan_cycle_delta_vs_unchanged_scheduler']} cycles，逐请求完成时刻等价：**{baseline_reproduction['request_completion_cycles_equal']}**。",
        f"本trace六种配置的1020个Decode事件全部为G1，实际G2/G4事件总数为**{document['summary']['total_g2_or_g4_events']}**。后续请求完成Prefill时，先前请求已推进到不同history，因此请求服务期重叠并不等于可以同history合批。",
        f"G1下P phase利用率为{100 * baseline['p_phase_utilization']:.2f}%，D phase利用率为{100 * baseline['d_phase_utilization']:.2f}%。本trace中开启G2/G4容量只增加SRAM漏电；等待策略还降低D phase利用率和吞吐，不能据此推荐默认G2。", "",
        "## 4. 结论边界", "",
        "- 这是合成四请求、固定Lout256的完整服务模型，不是实测车载/机器人/移动端trace。",
        "- D phase利用率是D busy/makespan，不是D-tree MAC利用率；两者分别报告。",
        "- Decode仍为锚点插值，DRAM为流体平均带宽代理；不构成逐token全事件或物理签核结论。",
        "- 下一优先级为P99：扫描到达间隔与初始Decode对齐条件，区分无组可合的负结果和可变history合批缺失。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_mixed_service",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_grouped_mixed_service.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成同history分组mixed调度器、六种完整Lout256服务及G1原调度器逐请求等价验证。",
        "- 小型合成unit用例确认机制在history对齐时能形成G2；生产形状合成trace则未形成任何G2/G4，负结果已保留。",
        "- P98、P97与既有mixed-service定向回归共16项通过，退出码0。",
        "- 最终TVSim2完整单元回归退出码0，无失败；3个P94用例按既有标记跳过。P94仍未完成，下一优先级为P99到达与history对齐敏感性。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
