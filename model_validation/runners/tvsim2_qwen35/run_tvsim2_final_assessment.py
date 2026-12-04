"""P79/P82/P84: traceable candidate assessment for the current TVSim2.0 scope.

This runner consolidates P67/P68/P76-P84 evidence without promoting a global
optimum. P4/SA1/D16/T16 is the high-throughput recommendation with explicit
area/energy tradeoffs; P8/P-only is the highest-throughput reference under the
current P67 service model, not a full-trace throughput guarantee.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P68 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_coarse_fine_rank/qwen35_coarse_fine_rank_v1.json"
P76 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
P77 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/qwen35_air_thermal_v1.json"
P78 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_dram_compare/qwen35_candidate_dram_compare_v1.json"
P80 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa2_thermal/qwen35_sa2_thermal_v1.json"
P81 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p2_evaluation/qwen35_p2_evaluation_v1.json"
P82 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_uncore_reevaluation/qwen35_uncore_reevaluation_v1.json"
P84 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/tvsim2_final_assessment/tvsim2_final_assessment_v1.json"
CSV_OUTPUT = OUTPUT.parent / "finalist_metrics.csv"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p79_TVSIM2_最终候选评估包_20261202.md"
TITLE = "TVSim2.0: A Thermal-Aware Vertical Simulation Framework for Design Space Exploration of Memory-Stacked Edge Accelerators"
FINALISTS = [
    "p1_sa1_d4t8_fixed_prefill",
    "p1_sa1_d8t16_fixed_prefill",
    "p1_sa2_d4t8_fixed_prefill",
    "p1_sa2_d8t16_fixed_prefill",
    "p4_sa1_d12t16_fixed_prefill",
    "p4_sa1_d16t16_fixed_prefill",
    "p2_sa1_d8t16_fixed_prefill",
    "p8_sa2_d4t8_p_only_fair",
]
RECOMMENDED = "p4_sa1_d16t16_fixed_prefill"
BALANCED_ALTERNATIVE = "p1_sa1_d8t16_fixed_prefill"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _percent(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def main() -> None:
    documents = {
        path: json.loads(path.read_text(encoding="utf-8"))
        for path in (P67, P68, P76, P77, P78, P80, P81, P82, P84)
    }
    p67, p68, p76, p77, p78, p80, p81, p82, p84 = (
        documents[path] for path in (P67, P68, P76, P77, P78, P80, P81, P82, P84)
    )
    top8 = {row["configuration"]: row for row in p67["top8"]}
    noc = {row["configuration"]: row for row in p76["results"]}
    dram = {row["configuration"]: row for row in p78["results"]}
    sa2 = {row["configuration"]: row for row in p80["results"]}
    assert set(FINALISTS) <= set(top8)
    thermal = {}
    for row in p77["results"]:
        thermal.setdefault(row["configuration"], {})[row["scenario"]] = row
    for row in p80["results"]:
        for point in row["thermal"]:
            thermal.setdefault(row["configuration"], {})[point["scenario"]] = point
    for point in p81["thermal"]:
        thermal.setdefault(p81["configuration"], {})[point["scenario"]] = point
    for point in p84["thermal"]:
        thermal.setdefault(p84["configuration"], {})[point["scenario"]] = point
    assert set(thermal) == set(FINALISTS)

    top8_rows = []
    finalists = []
    for name, item in top8.items():
        top8_rows.append({
            "configuration": name,
            "selection_order": item["selection_order"],
            "roles": item["roles"],
            "pareto_scenario_count": item["pareto_scenario_count"],
            "mean_objective_rank": item["mean_objective_rank"],
            "mixed_metrics": item["metrics_by_scenario"]["mixed"],
            "detailed_backend_and_thermal_coverage": name in FINALISTS,
        })
    for name in FINALISTS:
        coarse = top8[name]
        mixed_thermal = thermal[name]["mixed"]
        if name == p81["configuration"]:
            backend_reuse = p81["dram_reused_from"]
            fine_backend = {
                "noc_packets": p81["booksim"]["scheduled_packets"],
                "noc_cycle_change": None,
                "dram_requests": p81["dram_requests"],
                "dram_queue_retries": p81["dram_queue_retries"],
                "joint_noc_dram_cycle_change": p81["joint_cycle_change"],
                "joint_noc_dram_cycle_change_percent": p81["joint_cycle_change_percent"],
            }
        elif name == p84["configuration"]:
            backend_reuse = None
            fine_backend = {
                "noc_packets": p84["booksim"]["scheduled_packets"],
                "noc_cycle_change": None,
                "dram_requests": p84["dram"]["request_count"],
                "dram_queue_retries": p84["dram"]["queue_retries"],
                "joint_noc_dram_cycle_change": p84["joint_cycle_change"],
                "joint_noc_dram_cycle_change_percent": p84["joint_cycle_change_percent"],
            }
        else:
            backend_name = sa2[name]["backend_reused_from"] if name in sa2 else name
            backend_reuse = sa2[name]["backend_reused_from"] if name in sa2 else None
            fine_backend = {
                "noc_packets": noc[backend_name]["booksim"]["scheduled_packets"],
                "noc_cycle_change": noc[backend_name]["cycle_change"],
                "dram_requests": dram[backend_name]["request_count"],
                "dram_queue_retries": dram[backend_name]["queue_retries"],
                "joint_noc_dram_cycle_change": dram[backend_name]["joint_cycle_change"],
                "joint_noc_dram_cycle_change_percent": dram[backend_name]["joint_cycle_change_percent"],
            }
        finalists.append({
            "configuration": name,
            "coarse_roles": coarse["roles"],
            "p_d_content_area_mm2": coarse["manifest"]["audited_pd_area_mm2"],
            "mixed_service": coarse["metrics_by_scenario"]["mixed"],
            "backend_reused_from": backend_reuse,
            "fine_backend": fine_backend,
            "air_thermal": {
                "average_power_w": mixed_thermal["average_power_w"],
                "max_temperature_c": mixed_thermal["max_temperature_c"],
                "max_temperature_layer": mixed_thermal["max_temperature_layer"],
                "sustained_output_tokens_per_second": mixed_thermal["sustained_output_tokens_per_second"],
                "thermal_derating_required": mixed_thermal["thermal_derating_required"],
            },
        })
    recommended = next(row for row in finalists if row["configuration"] == RECOMMENDED)
    d12 = next(row for row in finalists if row["configuration"] == "p4_sa1_d12t16_fixed_prefill")
    d4 = next(row for row in finalists if row["configuration"] == "p1_sa1_d4t8_fixed_prefill")
    comparison = {
        "vs_p4_d12": {
            "area_change_percent": _percent(recommended["p_d_content_area_mm2"], d12["p_d_content_area_mm2"]),
            "energy_per_token_change_percent": _percent(
                recommended["mixed_service"]["energy_per_output_token_j"], d12["mixed_service"]["energy_per_output_token_j"]
            ),
            "throughput_change_percent": _percent(
                recommended["mixed_service"]["aggregate_output_tokens_per_second"], d12["mixed_service"]["aggregate_output_tokens_per_second"]
            ),
        },
        "vs_p1_d4": {
            "area_change_percent": _percent(recommended["p_d_content_area_mm2"], d4["p_d_content_area_mm2"]),
            "edp_change_percent": _percent(recommended["mixed_service"]["edp_j_s"], d4["mixed_service"]["edp_j_s"]),
            "throughput_change_percent": _percent(
                recommended["mixed_service"]["aggregate_output_tokens_per_second"], d4["mixed_service"]["aggregate_output_tokens_per_second"]
            ),
        },
        "vs_p8_ponly": p84["comparison_vs_d16"],
    }
    document = {
        "schema": "tvsim.final_candidate_assessment.v1",
        "title": TITLE,
        "scope": {
            "workload": "Qwen3.5-9B, B8, Lin=1024, short/mixed/long Lout service mixes, FP8/BF16, 500 MHz",
            "selection": "high-throughput candidate with area/energy tradeoffs within the explored P67 space and eight configurations with P76–P84 coverage",
            "not_claimed": "global optimum, full-trace iterative co-simulation, measured silicon power, complete logic die or thermal signoff",
        },
        "evidence_index": {
            "P67_unified_top8": {"path": str(P67.relative_to(ROOT)), "sha256": _sha(P67)},
            "P68_coarse_fine_rank": {"path": str(P68.relative_to(ROOT)), "sha256": _sha(P68)},
            "P76_candidate_noc": {"path": str(P76.relative_to(ROOT)), "sha256": _sha(P76)},
            "P77_air_thermal": {"path": str(P77.relative_to(ROOT)), "sha256": _sha(P77)},
            "P78_candidate_dram": {"path": str(P78.relative_to(ROOT)), "sha256": _sha(P78)},
            "P80_sa2_thermal": {"path": str(P80.relative_to(ROOT)), "sha256": _sha(P80)},
            "P81_p2_evaluation": {"path": str(P81.relative_to(ROOT)), "sha256": _sha(P81)},
            "P82_uncore_reevaluation": {"path": str(P82.relative_to(ROOT)), "sha256": _sha(P82)},
            "P84_p8_ponly_evaluation": {"path": str(P84.relative_to(ROOT)), "sha256": _sha(P84)},
        },
        "coverage_checklist": {
            "unified_top8_and_pareto": True,
            "coarse_fine_rank_validation": True,
            "candidate_noc_dram_event_comparison": True,
            "air_temperature_and_sustained_performance": True,
            "final_candidate_and_limitations": True,
        },
        "coarse_fine_validation": p68["summary"],
        "top8": top8_rows,
        "finalists": finalists,
        "recommendation": {
            "configuration": RECOMMENDED,
            "policy": "fixed P/D with Prefill-priority DRAM; high-throughput selection with explicit area/energy tradeoffs",
            "status": "current high-throughput recommendation under the P67 service model; not a global optimum, frozen chip or full-trace throughput guarantee",
            "nominal_logic_area_mm2": next(
                row["logic_mm2"] for row in p82["area_scenarios"]
                if row["configuration"] == RECOMMENDED and row["tier"] == "nominal"
            ),
            "reasons": [
                "It provides the highest mixed-service throughput under the P67 model among the fixed-PD candidates with equivalent fine-backend and thermal coverage",
                "P82 estimates 83.219 mm2 nominal logic/stack outline and 0.3845 Gb/mm2 per 32-Gb DRAM die",
                "Its P76–P78 small-prefix joint timing sensitivity is only +72 cycles and all backend traffic is conserved",
                "Its mixed-service Jetson-air HotSpot point remains below 85 C with unchanged sustained throughput",
                "P84 leaves P8/P-only as the highest-throughput reference under the current P67 service model, but its +1.500% throughput costs +171.322% P+D area and +134.391% energy/token",
            ],
            "quantified_comparison": comparison,
            "alternatives": {
                BALANCED_ALTERNATIVE: "balanced low-area/low-energy alternative; retain for energy- or area-first studies",
                "p1_sa1_d4t8_fixed_prefill": "smallest-area alternative with slightly lower energy/token but worse EDP and throughput",
                "p1_sa2_d4t8_fixed_prefill": "lowest-energy alternative, with P80 backend-equivalence and thermal coverage",
                "p1_sa2_d8t16_fixed_prefill": "lowest-EDP alternative, with P80 backend-equivalence and thermal coverage",
                "p4_sa1_d12t16_fixed_prefill": "16-core layout/Pareto alternative, not an intrinsic optimum",
                "p2_sa1_d8t16_fixed_prefill": "P2 Pareto alternative with a new 12-endpoint NoC and P81 thermal coverage",
                "p8_sa2_d4t8_p_only_fair": "highest-throughput reference under the current P67 service model with P84 backend/thermal coverage; not recommended at current area/energy cost",
            },
        },
        "limitations": [
            "P67/P68 contain interpolation and single-step Decode rank validation; they are not operation-level multi-request full-service replay",
            "P76/P78 use small early prefixes and independent one-pass backend delays, not full-trace iterative BookSim2-Ramulator2 co-simulation",
            "The Ramulator address map is subset-private and only one read plus one write flow per candidate is command-timed",
            "HotSpot uses steady average service power, five logic bands and proxy P/D/uncore attribution; transient, temperature-dependent leakage and P&R are open",
            "P80 reuses SA-invariant D-side backend evidence; P84 covers P8/P-only with a small-prefix one-pass backend and steady thermal proxy, not full-service replay",
        ],
    }
    _write(OUTPUT, document)
    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "configuration", "area_mm2", "energy_per_token_j", "edp_j_s", "tokens_per_second",
            "noc_packets", "dram_requests", "joint_cycle_change", "power_w", "max_temperature_c",
        ])
        for row in finalists:
            writer.writerow([
                row["configuration"], row["p_d_content_area_mm2"],
                row["mixed_service"]["energy_per_output_token_j"], row["mixed_service"]["edp_j_s"],
                row["mixed_service"]["aggregate_output_tokens_per_second"],
                row["fine_backend"]["noc_packets"], row["fine_backend"]["dram_requests"],
                row["fine_backend"]["joint_noc_dram_cycle_change"],
                row["air_thermal"]["average_power_w"], row["air_thermal"]["max_temperature_c"],
            ])
    lines = [
        "# P79/P82/P84 — TVSim2.0最终候选评估包", "",
        f"**{TITLE}**", "",
        "日期：2026-12-02；P84更新：2026-12-03  ", "状态：统一Top8、粗细校验、八候选NoC/DRAM/事件对照、风冷温度、持续性能与uncore重估已汇总。", "",
        "## 1. 当前推荐", "",
        f"推荐 **`{RECOMMENDED}`（fixed P/D＋Prefill优先）**作为综合面积与能耗约束的高吞吐候选；它不是当前P67服务模型的最高吞吐点，相关结论不构成全trace闭环吞吐保证、全局最优或冻结芯片。",
        f"- mixed：P+D面积 **{recommended['p_d_content_area_mm2']:.6f} mm²**，标称完整logic **{document['recommendation']['nominal_logic_area_mm2']:.6f} mm²**，能量/token **{recommended['mixed_service']['energy_per_output_token_j']:.9f} J**，EDP **{recommended['mixed_service']['edp_j_s']:.3f} J·s**，吞吐 **{recommended['mixed_service']['aggregate_output_tokens_per_second']:.6f} token/s**。",
        f"- 相对P4/D12：面积 **{comparison['vs_p4_d12']['area_change_percent']:+.3f}%**，能量/token **{comparison['vs_p4_d12']['energy_per_token_change_percent']:+.3f}%**，吞吐 **{comparison['vs_p4_d12']['throughput_change_percent']:+.3f}%**。",
        f"- 相对P1/D4：EDP **{comparison['vs_p1_d4']['edp_change_percent']:+.3f}%**，吞吐 **{comparison['vs_p1_d4']['throughput_change_percent']:+.3f}%**，代价是面积增加{comparison['vs_p1_d4']['area_change_percent']:+.3f}%。",
        f"- P8/P-only经P84补齐精细与热证据，当前P67 mixed服务模型吞吐再提高 **{comparison['vs_p8_ponly']['throughput_change_percent']:+.3f}%**，但P+D面积增加 **{comparison['vs_p8_ponly']['area_change_percent']:+.3f}%**、能量/token增加 **{comparison['vs_p8_ponly']['energy_per_token_change_percent']:+.3f}%**，因此不替代本推荐。",
        f"- 联合小前缀回灌仅 **{recommended['fine_backend']['joint_noc_dram_cycle_change']:+d} cycles**；mixed风冷 **{recommended['air_thermal']['average_power_w']:.6f} W / {recommended['air_thermal']['max_temperature_c']:.2f}°C**，持续吞吐未降频。", "",
        "## 2. 八个精细评估候选", "",
        "| 配置 | mixed能量/token J | token/s | NoC packets | DRAM requests | 联合Δcycles | mixed功率 W | Tmax °C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in finalists:
        lines.append(
            f"| {row['configuration']} | {row['mixed_service']['energy_per_output_token_j']:.9f} | "
            f"{row['mixed_service']['aggregate_output_tokens_per_second']:.4f} | {row['fine_backend']['noc_packets']} | "
            f"{row['fine_backend']['dram_requests']} | {row['fine_backend']['joint_noc_dram_cycle_change']:+d} | "
            f"{row['air_thermal']['average_power_w']:.4f} | {row['air_thermal']['max_temperature_c']:.2f} |"
        )
    lines += [
        "", "备选：P1/D8保留为均衡低面积/低能耗方案，P1/D4用于最小面积，SA2/D4用于最低能量，SA2/D8用于最低EDP，P4/D12用于16核折中，P2用于Pareto补充，P8/P-only作为当前P67服务模型的最高吞吐对照。SA2后端为图等价复用；P8/P-only已有P84专属后端与热证据。", "",
        "## 3. 可追溯证据与限制", "",
        f"- Top8：`{P67.relative_to(ROOT)}`",
        f"- 粗细校验：`{P68.relative_to(ROOT)}`；三指标Spearman=1，最大cycles误差0.011068%。",
        f"- NoC：`{P76.relative_to(ROOT)}`；DRAM：`{P78.relative_to(ROOT)}`；风冷：`{P77.relative_to(ROOT)}`；SA2：`{P80.relative_to(ROOT)}`；P2：`{P81.relative_to(ROOT)}`；uncore：`{P82.relative_to(ROOT)}`；P8/P-only：`{P84.relative_to(ROOT)}`。",
        f"- 汇总JSON：`{OUTPUT.relative_to(ROOT)}`；CSV：`{CSV_OUTPUT.relative_to(ROOT)}`", "",
        "限制：服务仍有插值；精细后端为小前缀独立一次性回灌；DRAM仅一读一写flow且地址为子集私有布局；热模型无瞬态和温度依赖漏电；uncore/P&R为敏感性估算，实测功耗和全trace联合闭环未闭合。", "",
        "联合回归：P82专项及TVSim2单元回归通过；本包一致性测试见`simulator_tests/tvsim2_qwen35/unit/test_tvsim2_final_assessment.py`。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["recommendation"], indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {CSV_OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
