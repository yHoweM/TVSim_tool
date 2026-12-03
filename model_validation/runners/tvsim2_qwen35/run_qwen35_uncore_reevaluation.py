"""P82: re-evaluate legacy uncore area and Jetson-air thermal sensitivity.

The withdrawn 82.232-mm2 sum is not restored. Area scenarios scale NoC by the
current endpoint count, use five LPDDR5 channels, make PCIe optional and expose
MC/PHY and DMA/P&R uncertainty explicitly. HotSpot adds independent uncore power
to the P4/D16 mixed point; this is a sensitivity sweep, not measured uncore power.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P76 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
P77 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/qwen35_air_thermal_v1.json"
HOTSPOT = ROOT / "third_party/hotspot/HotSpot/hotspot"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_uncore_reevaluation/qwen35_uncore_reevaluation_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p82_Qwen35_uncore重估与高吞吐热敏感性_20261202.md"
WORK = OUTPUT.parent / "artifacts"
AREA_CONFIGS = {
    "p4_sa1_d12t16_fixed_prefill": {"nodes": 18, "content": 34.64960270166712},
    "p4_sa1_d16t16_fixed_prefill": {"nodes": 22, "content": 35.7564979976877},
    "p8_sa2_d4t8_p_only_fair": {"nodes": 14, "content": 97.015163},
}
TIERS = {
    "low": {"mc_hb": 1.19 + 40.0 * 5 / 128, "pcie": 0.0, "dma_pr": 10.0},
    "nominal": {"mc_hb": 10.0, "pcie": 0.0, "dma_pr": 20.0},
    "high": {"mc_hb": 41.19, "pcie": 8.34, "dma_pr": 40.0},
}


def _area_rows() -> list[dict[str, Any]]:
    rows = []
    for name, config in AREA_CONFIGS.items():
        noc = 12.7 * config["nodes"] / 16
        for tier, parts in TIERS.items():
            uncore = noc + parts["mc_hb"] + parts["pcie"] + parts["dma_pr"]
            logic = config["content"] + uncore
            outline = max(80.0, logic)
            rows.append({
                "configuration": name, "tier": tier,
                "noc_mm2": noc, "mc_hb_mm2": parts["mc_hb"], "pcie_mm2": parts["pcie"],
                "dma_pr_mm2": parts["dma_pr"], "uncore_mm2": uncore,
                "pd_content_mm2": config["content"], "logic_mm2": logic,
                "stack_outline_mm2": outline,
                "density_gb_per_mm2_per_dram_die": 32.0 / outline,
                "within_80_160_outline": outline <= 160.0,
                "within_0_2_0_4_density": 0.2 <= 32.0 / outline <= 0.4,
            })
    return rows


def _thermal_rows(p77: dict[str, Any]) -> list[dict[str, Any]]:
    base = next(
        row for row in p77["results"]
        if row["configuration"] == "p4_sa1_d16t16_fixed_prefill" and row["scenario"] == "mixed"
    )
    source_dir = ROOT / base["artifact_dir"]
    results = []
    for extra in (0.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        point = WORK / f"d16_uncore_power_{int(extra)}w"
        point.mkdir(parents=True, exist_ok=True)
        for path in source_dir.iterdir():
            if path.is_file() and path.name not in {"power.ptrace", "hotspot.log", "out.steady"}:
                shutil.copy(path, point / path.name)
        lines = (source_dir / "power.ptrace").read_text(encoding="utf-8").splitlines()
        names = lines[0].split("\t")
        powers = list(map(float, lines[1].split("\t")))
        powers[names.index("Uncore_NoC_MC")] += extra
        (point / "power.ptrace").write_text(
            lines[0] + "\n" + "\t".join(f"{value:.9e}" for value in powers) + "\n", encoding="utf-8"
        )
        completed = subprocess.run(
            base["command"], cwd=point, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=120,
        )
        (point / "hotspot.log").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0 or "Simulation complete" not in completed.stdout:
            raise RuntimeError(f"HotSpot uncore sensitivity failed at {extra} W")
        max_temp = -math.inf
        for line in (point / "out.steady").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("Layer "):
                max_temp = max(max_temp, float(line.split()[1]) - 273.15)
        results.append({
            "extra_uncore_power_w": extra,
            "total_power_w": base["average_power_w"] + extra,
            "max_temperature_c": max_temp,
            "above_85c": max_temp >= 85.0,
            "artifact_dir": str(point.relative_to(ROOT)),
        })
    return results


def main() -> None:
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    p76 = json.loads(P76.read_text(encoding="utf-8"))
    p77 = json.loads(P77.read_text(encoding="utf-8"))
    area = _area_rows()
    thermal = _thermal_rows(p77)
    d16 = next(row for row in p67["top8"] if row["configuration"] == "p4_sa1_d16t16_fixed_prefill")
    p8 = next(row for row in p67["top8"] if row["configuration"] == "p8_sa2_d4t8_p_only_fair")
    d16_mixed = d16["metrics_by_scenario"]["mixed"]
    p8_mixed = p8["metrics_by_scenario"]["mixed"]
    comparison = {
        "p8_over_d16_throughput_percent": 100 * (p8_mixed["aggregate_output_tokens_per_second"] / d16_mixed["aggregate_output_tokens_per_second"] - 1),
        "p8_over_d16_area_percent": 100 * (p8_mixed["audited_pd_area_mm2"] / d16_mixed["audited_pd_area_mm2"] - 1),
        "p8_over_d16_energy_per_token_percent": 100 * (p8_mixed["energy_per_output_token_j"] / d16_mixed["energy_per_output_token_j"] - 1),
        "d16_over_d12_throughput_percent": 100 * (
            d16_mixed["aggregate_output_tokens_per_second"] /
            next(row for row in p67["top8"] if row["configuration"] == "p4_sa1_d12t16_fixed_prefill")["metrics_by_scenario"]["mixed"]["aggregate_output_tokens_per_second"] - 1
        ),
    }
    document = {
        "schema": "tvsim.qwen35_uncore_reevaluation.v1",
        "scope": {
            "objective": "throughput-first candidate review near the existing 30-mm2-class P+D content region",
            "area": "low/nominal/high uncore scenarios; no restoration of the mismatched 82.232-mm2 fixed sum",
            "thermal": "P4/D16 mixed Jetson-air HotSpot with independent 0–80 W uncore power sensitivity at 80 mm2",
            "temperature_interpretation": "85 C is the derating/safety threshold, not a target to tune toward",
        },
        "input_sha256": {
            "P67": hashlib.sha256(P67.read_bytes()).hexdigest(),
            "P76": hashlib.sha256(P76.read_bytes()).hexdigest(),
            "P77": hashlib.sha256(P77.read_bytes()).hexdigest(),
        },
        "legacy_audit": {
            "withdrawn_sum_mm2": 82.232,
            "components": {"noc": 12.7, "hb": 1.192, "mc_128ch": 40.0, "pcie": 8.34, "dma_pr": 20.0},
            "current_mismatch": "legacy MC/HB used 128 channels and 8.192 TB/s while the current event model uses five channels and 64 GB/s",
            "new_assumptions": "NoC scales by current endpoints; MC/PHY, optional PCIe and DMA/P&R remain scenario assumptions, not synthesized area",
        },
        "area_scenarios": area,
        "thermal_sensitivity": thermal,
        "throughput_comparison": comparison,
        "recommendation": {
            "configuration": "p4_sa1_d16t16_fixed_prefill",
            "reason": "highest throughput among currently fine-evaluated fixed-PD candidates; P8/P-only is only marginally faster but much larger and less efficient",
            "status": "throughput-first choice within current evidence, not a global optimum or complete logic-die signoff",
        },
        "limitations": [
            "P4/D12 and P4/D16 already exceed 30 mm2 P+D content; a complete approximately 30-mm2 logic die is not feasible without a new smaller-P DSE",
            "Nominal MC/PHY and DMA/P&R values are assumptions; low/high tiers are sensitivity bounds, not foundry or P&R proof",
            "The 80-mm2 HotSpot footprint is held fixed during independent uncore power sweeps; no uncore power is inferred from these temperatures",
            "P8/P-only has not completed equivalent backend/thermal evaluation and is not promoted despite its coarse throughput advantage",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P82 — Qwen3.5-9B uncore重估与高吞吐热敏感性", "",
        "日期：2026-12-02  ", "状态：旧82.232 mm²已完成分项重估；高吞吐候选和uncore功耗温度敏感性形成新证据。", "",
        "## 1. 高吞吐选择", "",
        "- 当前精细候选中推荐 **P4/SA1/D16/T16**：mixed吞吐54.392963 token/s，为fixed-PD最高。",
        f"- P8/P-only仅再快 **{comparison['p8_over_d16_throughput_percent']:.3f}%**，但P+D面积增加 **{comparison['p8_over_d16_area_percent']:.3f}%**、能量/token增加 **{comparison['p8_over_d16_energy_per_token_percent']:.3f}%**，且尚未完成同等级精细评估。",
        "- P4/D12和P4/D16的P+D内容已为34.650/35.756 mm²；完整约30 mm² logic die需要重新缩小P侧，不能通过删去uncore实现。", "",
        "## 2. uncore面积场景", "",
        "| 配置 | 档位 | uncore | logic | stack outline | 32Gb/outline |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in area:
        lines.append(
            f"| {row['configuration']} | {row['tier']} | {row['uncore_mm2']:.3f} | "
            f"{row['logic_mm2']:.3f} | {row['stack_outline_mm2']:.3f} | {row['density_gb_per_mm2_per_dram_die']:.4f} Gb/mm² |"
        )
    lines += [
        "", "标称档只是假设：NoC按端点缩放、5通道MC/PHY=10 mm²、无PCIe、DMA/P&R=20 mm²；low/high不是签核上下界。", "",
        "## 3. uncore功耗—温度敏感性", "",
        "| 额外uncore功率 W | 总功率 W | HotSpot最高温度 °C |",
        "|---:|---:|---:|",
    ]
    for row in thermal:
        lines.append(f"| {row['extra_uncore_power_w']:.0f} | {row['total_power_w']:.3f} | {row['max_temperature_c']:.2f} |")
    lines += [
        "", "当前约3 W的P+D服务功率解释了近52–53°C结果；60–85°C应由更高uncore/全SoC功耗引起，不能通过调参人为追求。85°C作为降频阈值保留。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 热敏感性工件：`model_validation/evidence/tvsim2_qwen35/qwen35_uncore_reevaluation/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_uncore_reevaluation",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_uncore_reevaluation.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"comparison": comparison, "thermal": thermal}, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
