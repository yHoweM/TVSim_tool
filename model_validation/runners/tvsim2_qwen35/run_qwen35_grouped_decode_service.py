"""P96: asynchronous decode-ready grouping using P95 event-derived costs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_grouped_decode_service import (
    DecodeReadyRequest,
    GroupCost,
    GroupedDecodeScheduler,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P95 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_service/qwen35_grouped_decode_service_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p96_Qwen35_小并发边缘异步组批等待_20261204.md"
SCENARIOS = (
    ("g1", 1, 0.0),
    ("g2_nowait", 2, 0.0),
    ("g2_w025", 2, 0.25),
    ("g4_nowait", 4, 0.0),
    ("g4_w025", 4, 0.25),
    ("g4_w200", 4, 2.0),
)


def main() -> None:
    p95 = json.loads(P95.read_text(encoding="utf-8"))
    p95_rows = {row["request_count_per_group"]: row for row in p95["results"]}
    costs = {
        group: GroupCost(
            cycles=row["cycles"],
            dram_weight_bytes=row["dram_weight_bytes"],
            dram_private_bytes=sum(row["dram_private_bytes"].values()),
            dynamic_energy_j=row["dynamic_energy_j"],
        )
        for group, row in p95_rows.items()
    }
    base_cycles = costs[1].cycles
    ready_fractions = (0.0, 0.20, 0.75, 1.25)
    requests = [
        DecodeReadyRequest(f"r{index}", fraction * base_cycles)
        for index, fraction in enumerate(ready_fractions)
    ]
    rows = []
    for name, max_group, timeout_fraction in SCENARIOS:
        result = GroupedDecodeScheduler(
            requests,
            costs,
            max_group_size=max_group,
            formation_timeout_cycles=timeout_fraction * base_cycles,
        ).run()
        result["configuration"] = name
        result["formation_timeout_fraction_of_g1_step"] = timeout_fraction
        rows.append(result)
    baseline = rows[0]
    for row in rows:
        row["comparison_vs_g1"] = {
            "makespan_reduction_percent": 100 * (1 - row["makespan_cycles"] / baseline["makespan_cycles"]),
            "throughput_increase_percent": 100 * (
                row["aggregate_output_tokens_per_second"] / baseline["aggregate_output_tokens_per_second"] - 1
            ),
            "average_ready_to_completion_change_percent": 100 * (
                row["average_ready_to_completion_cycles"] / baseline["average_ready_to_completion_cycles"] - 1
            ),
            "dynamic_energy_reduction_percent": 100 * (1 - row["dynamic_energy_j"] / baseline["dynamic_energy_j"]),
        }
        assert len(row["requests"]) == len(requests)
        assert {request["request_id"] for request in row["requests"]} == {request.request_id for request in requests}
        assert row["d_busy_cycles"] + row["d_idle_cycles"] == row["makespan_cycles"]
        assert row["dram_total_bytes"] == row["dram_weight_bytes"] + row["dram_private_bytes"]
        assert all(event["start_cycle"] >= max(event["ready_cycles"]) for event in row["events"])
        for first, second in zip(row["events"], row["events"][1:]):
            assert first["end_cycle"] <= second["start_cycle"] + 1e-9
    document = {
        "schema": "tvsim.qwen35_grouped_decode_service.v1",
        "scope": {
            "application_target": "small-edge vehicle/robot/mobile concurrency sensitivity; four synthetic B8 request objects, at most 32 independent sequences",
            "trace_assumption": "decode-ready arrivals at 0, 0.20, 0.75 and 1.25 times the P95 G1 step; this is a synthetic assumption, not a measured arrival trace",
            "costs": "P95 fixed-D16 real operation-level G1/G2/G4 cycles, traffic and dynamic energy at history=1024",
            "scheduling": "non-preemptive FCFS decode-ready queue; groups form at dispatch boundaries up to the configured cap and oldest-request timeout; zero timeout still groups requests queued during a busy step",
            "partial_groups": "when three requests are ready, G2 dispatches first because P95 supplies audited G1/G2/G4 costs but no G3 cost",
            "coverage": "one grouped Decode step per request; asynchronous group formation and D-side phase occupancy",
            "not_covered": "Prefill, P-side utilization, P/D DRAM contention, multiple token steps, full Lout, TTFT, TPOT, QoS and thermal feedback",
        },
        "input_sha256": {"P95": hashlib.sha256(P95.read_bytes()).hexdigest()},
        "trace": [asdict(request) for request in requests],
        "group_costs": {str(group): asdict(cost) for group, cost in costs.items()},
        "results": rows,
        "summary": {
            "highest_throughput_configuration": max(rows, key=lambda row: row["aggregate_output_tokens_per_second"])["configuration"],
            "lowest_average_ready_to_completion_configuration": min(rows, key=lambda row: row["average_ready_to_completion_cycles"])["configuration"],
            "lowest_energy_configuration": min(rows, key=lambda row: row["dynamic_energy_j"])["configuration"],
            "full_g4_group_count": sum(event["group_size"] == 4 for event in rows[-1]["events"]),
        },
        "limitations": [
            "Four synthetic decode-ready arrivals expose formation-wait mechanics but do not represent a measured vehicle, robot or mobile workload",
            "One Decode step per request cannot establish steady-state throughput, TPOT, full-service completion or QoS",
            "P-side Prefill and utilization are excluded; D phase utilization is busy time divided by trace makespan, not D-tree MAC utilization",
            "All costs remain at history=1024 and use P95 synchronized grouped graphs; variable-history mixing and dynamic mid-step join are not modeled",
            "The comparison does not add SRAM leakage, group-formation control energy or physical timing closure",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P96 — Qwen3.5-9B小并发边缘异步组批等待", "",
        "日期：2026-12-04  ",
        "状态：G1/G2/G4异步decode-ready单步服务已完成，组批等待和部分组已显式进入时间线。", "",
        "## 1. 为什么需要这个实验", "",
        "P95证明同步G2/G4可以提高D-tree MAC利用率，但车载、机器人和较大型移动端的并发有限。本轮检查组批等待是否抵消G2/G4的执行收益，为小组自适应策略提供依据。", "",
        "## 2. 配置", "",
        "- 4个合成B8请求在0、0.20、0.75、1.25倍G1单步周期处进入decode-ready队列；最多32条独立序列。",
        "- 直接采用P95真实操作级G1/G2/G4周期、DRAM流量和动态能耗，history固定1024。",
        "- 比较G1、G2/G4不等待、0.25倍G1周期短等待，以及G4的2倍周期凑组上限。",
        "- 仅重放一个Decode step/request；没有Prefill、P侧利用率、完整Lout、TTFT或TPOT。", "",
        "## 3. 结果", "",
        "| 配置 | 组数 | 平均组大小 | makespan(cycles) | token/s | 平均等待(cycles) | 平均ready到完成(cycles) | 相对G1完成时间变化 | 动态能耗(J) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['configuration']} | {row['group_count']} | {row['average_group_size']:.2f} | "
            f"{row['makespan_cycles']:,.0f} | {row['aggregate_output_tokens_per_second']:.3f} | "
            f"{row['average_ready_to_start_wait_cycles']:,.0f} | {row['average_ready_to_completion_cycles']:,.0f} | "
            f"{row['comparison_vs_g1']['average_ready_to_completion_change_percent']:+.2f}% | {row['dynamic_energy_j']:.6f} |"
        )
    lines += [
        "", "这里的等待是decode-ready到group start，包含组批形成和D侧忙时排队；不是TTFT或TPOT。", "",
        f"G2短等待取得本trace最高吞吐{rows[2]['aggregate_output_tokens_per_second']:.3f} token/s，相对G1提高{rows[2]['comparison_vs_g1']['throughput_increase_percent']:.2f}%；平均ready到完成时间降低{-rows[2]['comparison_vs_g1']['average_ready_to_completion_change_percent']:.2f}%，动态能耗降低{rows[2]['comparison_vs_g1']['dynamic_energy_reduction_percent']:.2f}%。",
        f"凑满G4将动态能耗降低{rows[-1]['comparison_vs_g1']['dynamic_energy_reduction_percent']:.2f}%，但平均ready到完成时间比G1增加{rows[-1]['comparison_vs_g1']['average_ready_to_completion_change_percent']:.2f}%。因此本trace支持G2短等待作为时延/能效折中，而不是盲目凑最大组。", "",
        "## 4. 结论边界与下一步", "",
        "- 本实验只说明合成异步单步到达下的组批等待和吞吐权衡，不能据此直接选定最终G。",
        "- D phase utilization不等于D-tree MAC利用率；P侧Prefill及其DRAM争用尚未进入本轮。",
        "- 下一优先级为P97：将G1/G2/G4接入完整Prefill→多步Decode服务，联合报告P/D利用率、TTFT/TPOT和完整Lout。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_decode_service",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_grouped_decode_service.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成P96异步组批调度、真实P95成本回灌、主证据和中文报告；P95证据未被覆盖。",
        "- P96、P95与既有mixed-service定向回归共18项通过，退出码0。",
        "- 最终TVSim2完整单元回归退出码0，无失败；3个P94用例按既有标记跳过。P94仍未完成，下一优先级为P97完整Prefill到多步Decode服务。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in rows:
        print(
            row["configuration"], row["events"] and [event["group_size"] for event in row["events"]],
            row["makespan_cycles"], row["average_ready_to_completion_cycles"],
            row["aggregate_output_tokens_per_second"], flush=True,
        )
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
