"""Build auditable TVSim2.0 candidate tables and quantitative DSE figures."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
P64 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_weight_bank_dse/qwen35_weight_bank_dse_v1.json"
P65 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sram_capacity_dse/qwen35_sram_capacity_dse_v1.json"
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
OUT = ROOT / "model_validation/evidence/tvsim2_qwen35/tvsim2_candidate_summary"
FIG = ROOT / "process/tvsim2_qwen35/figures/candidates"
REPORT = ROOT / "process/tvsim2_qwen35/notes/TVSIM2_当前候选与logic_die面积_20261202.md"

CANDIDATES = [
    ("P1/SA1/D4/T8", "p1_sa1_d4t8_fixed_prefill", "最小P+D面积"),
    ("P1/SA2/D8/T16", "p1_sa2_d8t16_fixed_prefill", "最低EDP（当前账目）"),
    ("P4/SA1/D8/T16", "p4_sa1_d8t16_fixed_prefill", "均衡主候选"),
    ("P8/SA1/D4/T8", "p8_sa1_d4t8_p_only_fair", "P-only面积对照"),
    ("P8/SA2/D4/T8", "p8_sa2_d4t8_p_only_fair", "最高吞吐/最低p95 TPOT"),
]
COLORS = {
    "P1/SA1/D4/T8": "#2C6EAB",
    "P1/SA2/D8/T16": "#7A5195",
    "P4/SA1/D8/T16": "#D9822B",
    "P8/SA1/D4/T8": "#4C8C6B",
    "P8/SA2/D4/T8": "#B44C4C",
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def row_for(scenario: dict[str, Any], configuration: str) -> dict[str, Any]:
    return next(row for row in scenario["results"] if row["configuration"] == configuration)


def write_source_data(document: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "candidate_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "scenario", "candidate", "role", "configuration", "audited_pd_area_mm2",
            "energy_per_output_token_j", "edp_j_s", "p95_tpot_cycles",
            "aggregate_output_tokens_per_second",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scenario in document["scenarios"]:
            for label, configuration, role in CANDIDATES:
                row = row_for(scenario, configuration)
                writer.writerow({
                    "scenario": scenario["scenario_id"], "candidate": label, "role": role,
                    "configuration": configuration,
                    **{key: row[key] for key in fields[4:]},
                })


def plot_pareto(document: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 7,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.8, "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharex=True, sharey=True)
    titles = ["Short output mix", "Mixed output mix", "Long output mix"]
    for ax, scenario, title in zip(axes, document["scenarios"], titles, strict=True):
        feasible = [row for row in scenario["results"] if row["qos"]["feasible"]]
        pareto = set(scenario["selection"]["area_energy_edp_tpot_throughput_pareto"])
        ax.scatter(
            [row["audited_pd_area_mm2"] for row in feasible],
            [row["aggregate_output_tokens_per_second"] for row in feasible],
            s=10, color="#C9CDD2", alpha=0.45, linewidths=0, label="Feasible points",
        )
        selected = [row for row in feasible if row["configuration"] in pareto]
        ax.scatter(
            [row["audited_pd_area_mm2"] for row in selected],
            [row["aggregate_output_tokens_per_second"] for row in selected],
            s=16, color="#34495E", alpha=0.75, linewidths=0, label="Pareto points",
        )
        for label, configuration, _ in CANDIDATES:
            row = row_for(scenario, configuration)
            ax.scatter(
                row["audited_pd_area_mm2"], row["aggregate_output_tokens_per_second"],
                s=42, color=COLORS[label], marker="D", edgecolor="white", linewidth=0.6,
                zorder=5,
            )
        ax.set_title(title)
        ax.set_xlabel("Audited P+D content area (mm²)")
        ax.grid(axis="both", color="#E5E7E9", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Aggregate throughput (output token/s)")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color="#C9CDD2", label="Feasible"),
        plt.Line2D([], [], marker="o", linestyle="", color="#34495E", label="Pareto"),
    ]
    for label, _, _ in CANDIDATES:
        handles.append(plt.Line2D([], [], marker="D", linestyle="", color=COLORS[label], label=label))
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.10),
        ncol=4, frameon=False, fontsize=6.4,
    )
    fig.suptitle("TVSim2.0 candidate DSE: throughput versus audited P+D area", y=0.99)
    fig.text(
        0.5, 0.015,
        "Model-based proxies; common synthetic traces. Areas exclude NoC, DMA, PHY, controllers and P&R.",
        ha="center", fontsize=6.2, color="#4B5563",
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.34, wspace=0.12)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"tvsim2_candidate_pareto.{suffix}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_area_breakdown(document: dict[str, Any]) -> None:
    scenario = next(row for row in document["scenarios"] if row["scenario_id"].startswith("mixed_"))
    labels = [label for label, _, _ in CANDIDATES]
    components = ["P-SRAM", "P-SA", "P-vector", "P-SFU", "P-control/RF", "D-side"]
    component_colors = ["#8DB6D9", "#D9822B", "#7A5195", "#4C8C6B", "#A5A9AD", "#B44C4C"]
    values = {component: [] for component in components}
    totals = []
    for label, configuration, _ in CANDIDATES:
        row = row_for(scenario, configuration)
        area = document["area_model"][f"p{row['p_cores']}_sa{row['sa_count']}"]
        breakdown = area["breakdown_mm2_per_core"]
        for component, key in zip(components, ["sram", "sa_128x128", "vector", "sfu", "control_rf"]):
            values[component].append(breakdown[key] * row["p_cores"])
        values["D-side"].append(row["d_area_mm2"])
        totals.append(row["audited_pd_area_mm2"])

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = list(range(len(labels)))
    bottom = [0.0] * len(labels)
    for component, color in zip(components, component_colors, strict=True):
        ax.bar(x, values[component], bottom=bottom, color=color, width=0.72, label=component)
        bottom = [base + value for base, value in zip(bottom, values[component])]
    for index, total in enumerate(totals):
        ax.text(index, total + 1.5, f"{total:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Audited content area (mm²)")
    ax.set_ylim(0, max(totals) * 1.15)
    ax.grid(axis="y", color="#E5E7E9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.set_title("Candidate area decomposition; SoC infrastructure is excluded")
    fig.text(
        0.5, 0.01,
        "SA uses LLMCompass proxy; vector/SFU use ASAP7; SRAM uses CACTI. No P&R signoff.",
        ha="center", fontsize=6.5, color="#4B5563",
    )
    fig.subplots_adjust(left=0.09, right=0.78, top=0.88, bottom=0.20)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"tvsim2_candidate_area_breakdown.{suffix}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_report(
    p63: dict[str, Any],
    p64: dict[str, Any],
    p65: dict[str, Any],
    p66: dict[str, Any],
) -> None:
    mixed = next(row for row in p63["scenarios"] if row["scenario_id"].startswith("mixed_"))
    p66_mixed = next(row for row in p66["scenarios"] if row["lout_mix"] == "mixed")
    lines = [
        "# TVSim2.0 当前候选与 logic die 面积口径", "",
        "Title: **TVSim2.0: A Thermal-Aware Vertical Simulation Framework for Design Space Exploration of Memory-Stacked Edge Accelerators**", "",
        "本文档只汇总当前已扫描空间的模型结果，不构成全局最优、硅测或签核结论。", "",
        "## P63 候选对比（mixed 负载）", "",
        "| 候选 | 角色 | P+D内容面积 mm² | 能量/token J | EDP J·s | p95 TPOT cycles | 吞吐 token/s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, configuration, role in CANDIDATES:
        row = row_for(mixed, configuration)
        lines.append(
            f"| {label} | {role} | {row['audited_pd_area_mm2']:.6f} | "
            f"{row['energy_per_output_token_j']:.9f} | {row['edp_j_s']:.3f} | "
            f"{row['p95_tpot_cycles']:.0f} | {row['aggregate_output_tokens_per_second']:.6f} |"
        )
    lines += [
        "", "P63网格中的均衡候选为 **P4/SA1/D8/T16固定PD**，低面积点为 **P1/SA1/D4/T8固定PD**。P66进一步扩展D核数量；统一P63/P66的Top8及外部control见 `process/tvsim2_qwen35/notes/p67_Qwen35_统一Top8_Pareto粗筛_20261202.md`。", "",
        "## P66：D4/D8/D12/D16扩展对照", "",
        "固定P4/SA1、每核T16@64-lane。下表均为mixed负载、固定PD＋Prefill优先：", "",
        "| 配置 | 总核数 | P+D面积 mm² | 能量/token J | EDP J·s | p95 TPOT cycles | 吞吐 token/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cores in (4, 8, 12, 16):
        row = next(
            row for row in p66_mixed["results"]
            if row["configuration"] == f"p4_d{cores}t16_fixed_prefill"
        )
        lines.append(
            f"| P4/D{cores}/T16 | {row['total_cores']} | {row['audited_pd_area_mm2']:.6f} | "
            f"{row['energy_per_output_token_j']:.9f} | {row['edp_j_s']:.3f} | "
            f"{row['p95_tpot_cycles']:.0f} | {row['aggregate_output_tokens_per_second']:.6f} |"
        )
    lines += [
        "", "D8在short/mixed/long中均保持最低能量/token；D16取得最低EDP、最低p95 TPOT和最高吞吐，但相对D8的mixed EDP仅降低0.4527%，能量和P+D面积分别增加0.7806%和6.5999%。D12对应P4+D12=16核，但能量和EDP均非全局最佳；它只是布局规则性折中候选，不能预设为最优。", "",
        "D12/D16各使用17个真实事件锚点和2个held-out中点；最大周期/能量插值误差为0.002386%/0.000618%，D8/T16复现P62误差为0。", "",
        "## P65：P/D SRAM容量与驻留", "",
    ]
    p65_p = p65["comparisons"]["p_full_x_vs_baseline"]
    p65_d = p65["comparisons"]["d8_all_state_vs_baseline"]
    lines += [
        f"- P侧67→123 bank/core启用完整X跨层驻留，DRAM减少{p65_p['dram_reduction_percent']:.4f}%、周期改善{100 * (p65_p['cycle_speedup'] - 1):.4f}%，但能量增加{p65_p['energy_change_percent']:.4f}%、EDP增加{p65_p['edp_change_percent']:.4f}%、P面积增加{p65_p['area_change_percent']:.4f}%。",
        f"- D8缓存全部24层GDN状态只减少{p65_d['dram_reduction_percent']:.4f}% DRAM并提速{100 * (p65_d['cycle_speedup'] - 1):.4f}%，但能量增加{p65_d['energy_change_percent']:.4f}%、EDP增加{p65_d['edp_change_percent']:.4f}%。",
        "- 中间容量若不改变驻留图，只计面积/漏电敏感性，不虚构性能收益。本轮能量、EDP和面积均支持最小可行容量，不存在能效意义上的扩容knee。",
        "- D结果为h=1024暖缓存单步proxy，不含首次填充、完整Lout、多请求QoS或KV全历史驻留。", "",
        "## 面积边界：撤销82.232 mm²固定加法", "",
        "目前严格可审计的是 **P+D内容面积**，不是完整logic die。历史 `NoC 12.7 + HB 1.192 + MC 40 + PCIe 8.34 + DMA/P&R 20 = 82.232 mm²` 混合了旧16核、128通道、8.192 TB/s配置和任意预留，不再用于当前候选的整die估算或DSE筛选。", "",
        "最严重的不一致是：当前事件模型使用共享128 B/cycle，即500 MHz下64 GB/s；旧MC/HB面积却对应128×64 GB/s=8.192 TB/s。NoC也混用了不同的link位宽、核数和频率。82.232既可能高估旧通道资源，又遗漏PHY、时钟和真实P&R，不能称为保守上界。", "",
        "每个DRAM die为32 Gb、目标密度0.2–0.4 Gb/mm²时，DRAM/stack outline为80–160 mm²。`F_stack=max(A_logic,A_DRAM)`；logic低于80 mm²无需人为填满，高于160 mm²才在当前对齐outline假设下不可行。机械package substrate footprint另记，不用于计算DRAM die密度。", "",
        "| 候选 | P+D内容面积 mm² | 距160 mm²的uncore＋白空间预算 mm² |",
        "|---|---:|---:|",
    ]
    area_rows = [(CANDIDATES[0], row_for(mixed, CANDIDATES[0][1])), (CANDIDATES[2], row_for(mixed, CANDIDATES[2][1])), (CANDIDATES[4], row_for(mixed, CANDIDATES[4][1]))]
    for (label, _, _), row in area_rows:
        lines.append(f"| {label} | {row['audited_pd_area_mm2']:.6f} | {160 - row['audited_pd_area_mm2']:.6f} |")
    lines += [
        "", "这些只是预算余额，不是面积可行性证明。后续按NoC端点/拓扑、MC/PHY通道、DMA、可选PCIe和显式whitespace重估，并做low/nominal/high鲁棒可行性分析。", "",
        "## P64 第二权重 bank 的结果", "",
        "| P核 | SA2加速（1 bank） | SA2加速（2 banks） | 第二bank加速（SA2） | Decode第二bank加速 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for p in (1, 4, 8):
        prefill = p64["summary"]["prefill"][str(p)]
        decode = p64["summary"]["decode"][str(p)]
        lines.append(
            f"| P{p} | {prefill['sa2_speedup_wb1']:.6f}× | {prefill['sa2_speedup_wb2']:.6f}× | "
            f"{prefill['wb2_speedup_sa2']:.6f}× | {decode['wb2_speedup_sa2']:.6f}× |"
        )
    lines += [
        "", "第二权重bank的Decode加速为1.0，Prefill在SA2下也只约0.12%。P64是24点机制级事件扫描，不是完整服务QoS实验。", "",
        "## 图件与源数据", "",
        "- `process/tvsim2_qwen35/figures/candidates/tvsim2_candidate_pareto.{png,svg,pdf}`",
        "- `process/tvsim2_qwen35/figures/candidates/tvsim2_candidate_area_breakdown.{png,svg,pdf}`",
        "- `model_validation/evidence/tvsim2_qwen35/tvsim2_candidate_summary/candidate_metrics.csv`",
        "- P65：`process/tvsim2_qwen35/notes/p65_Qwen35_PD_SRAM容量驻留DSE_20261202.md`",
        "- P66：`model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json`",
        "- 统一Top8：`process/tvsim2_qwen35/notes/p67_Qwen35_统一Top8_Pareto粗筛_20261202.md`",
        "- 粗细排序：`process/tvsim2_qwen35/notes/p68_Qwen35_Top8粗细Decode排序校验_20261202.md`", "",
        "现有图件只画P63候选；P65/P66数值以各自证据和本报告为准。所有面积均为P+D内容proxy，不能与已撤销的82.232 mm²历史项拼接。", "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p63 = load(P63)
    p64 = load(P64)
    p65 = load(P65)
    p66 = load(P66)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    write_source_data(p63)
    plot_pareto(p63)
    plot_area_breakdown(p63)
    write_report(p63, p64, p65, p66)
    summary = {
        "schema": "tvsim.tvsim2_candidate_summary.v2",
        "title": "TVSim2.0: A Thermal-Aware Vertical Simulation Framework for Design Space Exploration of Memory-Stacked Edge Accelerators",
        "scope": "current audited model and scanned candidates only; no silicon or signoff claim",
        "area_boundary": {
            "candidate_figures": "P63 P+D content only; P65/P66 are reported separately",
            "dram_gbit_per_die": 32,
            "target_stack_outline_mm2": [80, 160],
            "full_logic_die_status": "not closed; the mismatched legacy 82.232-mm2 sum is excluded",
        },
        "sources": {"p63": str(P63), "p64": str(P64), "p65": str(P65), "p66": str(P66)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved figures under {FIG}")
    print(f"Saved report {REPORT}")


if __name__ == "__main__":
    main()
