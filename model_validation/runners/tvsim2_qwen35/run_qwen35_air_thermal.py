"""P77: steady Jetson-air HotSpot screening for four Top8 service candidates.

Total sustained power comes directly from the current P63/P66 service rows.
DRAM and NoC powers use their existing byte coefficients. Residual dynamic power
(compute + local SRAM) is split between P and D by non-SRAM content area, and
static power by 64-KiB bank count; those two attribution rules are thermal
placement proxies, not new energy-model claims. The 80 mm2 stack outline is the
minimum allowed by the current 32 Gb/die, 0.4 Gb/mm2 boundary.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto import _canonical
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import audited_d_area
from third_party.hotspot.dse81_floorplan import render_hotspot_config_dse
from third_party.hotspot.generate_configs import render_flp_single_block, render_lcf
from tvsim_core.energy.thermal import ThermalRCConfig

ROOT = Path(__file__).resolve().parents[3]
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
HOTSPOT = ROOT / "third_party/hotspot/HotSpot/hotspot"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/qwen35_air_thermal_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p77_Qwen35_Top8风冷HotSpot稳态评估_20261202.md"
WORK = OUTPUT.parent / "artifacts"
CONFIGS = [
    "p1_sa1_d4t8_fixed_prefill",
    "p1_sa1_d8t16_fixed_prefill",
    "p4_sa1_d12t16_fixed_prefill",
    "p4_sa1_d16t16_fixed_prefill",
]
OUTLINE_MM2 = 80.0
NOC_DRAM_RATIO = 9389539328 / 8886845440
DRAM_PJ_PER_BYTE = 5.28
NOC_PJ_PER_BYTE = 8.0
THROTTLE_C = 85.0


def _source_rows(p63: dict[str, Any], p66: dict[str, Any], mix: str) -> dict[str, dict[str, Any]]:
    rows = {}
    for document in (p63, p66):
        scenario = next(item for item in document["scenarios"] if item["lout_mix"] == mix)
        for row in scenario["results"]:
            name, _ = _canonical(row)
            if name in CONFIGS:
                rows[name] = row
    assert set(rows) == set(CONFIGS)
    return rows


def _areas(
    p63: dict[str, Any], name: str, p: int, sa: int, d: int, trees: int,
    outline_mm2: float = OUTLINE_MM2,
) -> dict[str, float]:
    p_model = p63["area_model"][f"p{p}_sa{sa}"]
    p_parts = p_model["breakdown_mm2_per_core"]
    p_sram = p_parts["sram"] * p
    p_compute = sum(p_parts[key] for key in ("sa_128x128", "vector", "sfu", "control_rf")) * p
    d_parts = audited_d_area(d, trees)["breakdown_mm2"]
    d_sram = d_parts["sram"]
    d_compute = sum(d_parts[key] for key in ("dtree", "vector", "sfu", "regfile"))
    return {
        "P_Compute": p_compute, "P_SRAM": p_sram,
        "D_Compute": d_compute, "D_SRAM": d_sram,
        "Uncore_NoC_MC": outline_mm2 - p_compute - p_sram - d_compute - d_sram,
    }


def _powers(
    row: dict[str, Any], areas: dict[str, float], p: int, d_banks: int,
    p_only: bool = False,
) -> dict[str, float]:
    time_s = row["makespan_s_at_500mhz"]
    dram_energy = row["dram_total_bytes"] * DRAM_PJ_PER_BYTE * 1e-12
    noc_energy = row["dram_total_bytes"] * NOC_DRAM_RATIO * NOC_PJ_PER_BYTE * 1e-12
    residual = row["dynamic_energy_j"] - dram_energy - noc_energy
    assert residual > 0
    p_compute = areas["P_Compute"]
    d_compute = areas["D_Compute"]
    p_banks = p * 67
    powers = {
        "P_Compute": residual / time_s if p_only else residual / time_s * p_compute / (p_compute + d_compute),
        "D_Compute": 0.0 if p_only else residual / time_s * d_compute / (p_compute + d_compute),
        "P_SRAM": row["static_energy_j"] / time_s * p_banks / (p_banks + d_banks),
        "D_SRAM": row["static_energy_j"] / time_s * d_banks / (p_banks + d_banks),
        "Uncore_NoC_MC": noc_energy / time_s,
    }
    for die in range(4):
        powers[f"DRAM_die{die}"] = dram_energy / time_s / 4
    assert math.isclose(sum(powers.values()), row["energy_j"] / time_s, rel_tol=1e-9)
    return powers


def _logic_flp(areas: dict[str, float], outline_mm2: float = OUTLINE_MM2) -> str:
    side_mm = math.sqrt(outline_mm2)
    side_m = side_mm * 1e-3
    y = 0.0
    lines = []
    for name in ("P_Compute", "D_Compute", "P_SRAM", "D_SRAM", "Uncore_NoC_MC"):
        height = areas[name] / side_mm * 1e-3
        lines.append(f"{name}\t{side_m:.9e}\t{height:.9e}\t0.0\t{y:.9e}")
        y += height
    assert math.isclose(y, side_m, rel_tol=1e-9)
    return "\n".join(lines) + "\n"


def _run_point(
    name: str, mix: str, row: dict[str, Any], areas: dict[str, float],
    p: int, d_banks: int, thermal: ThermalRCConfig,
    outline_mm2: float = OUTLINE_MM2, p_only: bool = False,
) -> dict[str, Any]:
    point = WORK / name / mix
    point.mkdir(parents=True, exist_ok=True)
    powers = _powers(row, areas, p, d_banks, p_only=p_only)
    names = [f"DRAM_die{die}" for die in reversed(range(4))]
    names += ["P_Compute", "D_Compute", "P_SRAM", "D_SRAM", "Uncore_NoC_MC"]
    (point / "power.ptrace").write_text(
        "\t".join(names) + "\n" + "\t".join(f"{powers[name]:.9e}" for name in names) + "\n",
        encoding="utf-8",
    )
    (point / "logic.flp").write_text(_logic_flp(areas, outline_mm2), encoding="utf-8")
    (point / "stack.lcf").write_text(render_lcf(thermal), encoding="utf-8")
    side_m = math.sqrt(outline_mm2 * 1e-6)
    for die in range(4):
        (point / f"dram_die{die}.flp").write_text(render_flp_single_block(f"DRAM_die{die}", side_m), encoding="utf-8")
        (point / f"hb_{die}.flp").write_text(render_flp_single_block(f"HB_{die}", side_m), encoding="utf-8")
    (point / "hotspot.config").write_text(
        render_hotspot_config_dse(thermal, side_m, cooling="jetson_air"), encoding="utf-8"
    )
    command = [
        str(HOTSPOT), "-c", "hotspot.config", "-f", "logic.flp", "-p", "power.ptrace",
        "-model_type", "grid", "-grid_layer_file", "stack.lcf",
        "-grid_steady_file", "out.steady", "-grid_map_mode", "avg",
    ]
    completed = subprocess.run(
        command, cwd=point, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=120,
    )
    (point / "hotspot.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or "Simulation complete" not in completed.stdout:
        raise RuntimeError(f"HotSpot failed for {name}/{mix}; see {point / 'hotspot.log'}")
    temperatures = {}
    layer = None
    for line in (point / "out.steady").read_text(encoding="utf-8").splitlines():
        if line.startswith("Layer "):
            layer = int(line.split()[1].rstrip(":"))
            temperatures[f"layer_{layer}"] = -math.inf
        elif layer is not None and line.strip():
            temperatures[f"layer_{layer}"] = max(
                temperatures[f"layer_{layer}"], float(line.split()[1]) - 273.15
            )
    assert temperatures
    max_temp = max(temperatures.values())
    return {
        "configuration": name, "scenario": mix,
        "stack_outline_mm2": outline_mm2,
        "compute_policy": "p_only" if p_only else "fixed_or_shared_pd",
        "service_makespan_s": row["makespan_s_at_500mhz"],
        "service_energy_j": row["energy_j"],
        "average_power_w": row["energy_j"] / row["makespan_s_at_500mhz"],
        "power_breakdown_w": powers,
        "max_temperature_c": max_temp,
        "max_temperature_layer": max(temperatures, key=temperatures.get),
        "temperatures_c": temperatures,
        "thermal_derating_required": max_temp >= THROTTLE_C,
        "sustained_output_tokens_per_second": (
            None if max_temp >= THROTTLE_C else row["aggregate_output_tokens_per_second"]
        ),
        "baseline_output_tokens_per_second": row["aggregate_output_tokens_per_second"],
        "artifact_dir": str(point.relative_to(ROOT)),
        "command": command,
    }


def main() -> None:
    p63 = json.loads(P63.read_text(encoding="utf-8"))
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    thermal = ThermalRCConfig(stack_area_mm2=OUTLINE_MM2, coolant_temp_c=50.0)
    results = []
    for mix in ("short", "mixed", "long"):
        rows = _source_rows(p63, p66, mix)
        for name in CONFIGS:
            row = rows[name]
            _, compact = _canonical(row)
            p, d, sa = compact["p_cores"], compact["d_cores"], compact["sa_per_p_core"]
            areas = _areas(p63, name, p, sa, d, compact["trees_per_d_core"])
            d_banks = next(
                item["manifest"]["d_sram_banks_total"] for item in p67["top8"]
                if item["configuration"] == name
            )
            results.append(_run_point(name, mix, row, areas, p, d_banks, thermal))
    document = {
        "schema": "tvsim.qwen35_air_thermal.v1",
        "scope": {
            "coverage": "four Top8 configurations x short/mixed/long service scenarios",
            "cooling": "Jetson AGX Orin worked-example air boundary: ambient 50 C, r_convec=0.58 K/W",
            "outline": "80 mm2 square stack, four DRAM dies + logic, minimum current density boundary",
            "model": "HotSpot 7.0 64x64 grid steady state; no transient, temperature-dependent leakage or DTM",
            "power": "current service-row energy/makespan; DRAM/NoC byte terms exact within existing coefficients; P/D residual-by-compute-area and static-by-bank attribution are proxies",
            "sustained_performance": "baseline service throughput retained only when max temperature <85 C; no performance derating model applied",
        },
        "input_sha256": {
            "P63": hashlib.sha256(P63.read_bytes()).hexdigest(),
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "P67": hashlib.sha256(P67.read_bytes()).hexdigest(),
        },
        "thermal_parameters": thermal.provenance(),
        "results": results,
        "summary": {
            "point_count": len(results),
            "max_temperature_c": max(row["max_temperature_c"] for row in results),
            "points_below_85c": sum(row["max_temperature_c"] < THROTTLE_C for row in results),
            "all_sustained_throughput_unchanged": all(
                row["sustained_output_tokens_per_second"] == row["baseline_output_tokens_per_second"]
                for row in results
            ),
        },
        "limitations": [
            "Steady average service power does not capture prefill/decode transients, local hot spots beyond the five logic bands, or thermal capacitance",
            "The 80 mm2 uncore band is a layout placeholder; complete NoC/DMA/PHY/MC area and floorplan are not closed",
            "P/D residual and static power attribution are placement proxies, not new module-level energy measurements",
            "No full-trace BookSim2 feedback, Ramulator2 timing feedback, thermal throttling, measured power or final-candidate ranking is included",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P77 — Qwen3.5-9B Top8风冷HotSpot稳态评估", "",
        "日期：2026-12-02  ", "状态：四个Top8配置×三种服务场景的12个Jetson风冷HotSpot稳态点全部完成。", "",
        "- 边界：80 mm² stack、4 DRAM die＋logic、50°C环境、0.58 K/W风冷等效热阻。",
        "- 总功率直接来自当前服务能量/makespan；P/D动态残余按非SRAM面积、静态按64-KiB bank数分配，属于布局proxy。", "",
        "| 配置 | 场景 | 平均功率 W | 最高温度 °C | 持续token/s |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['configuration']} | {row['scenario']} | {row['average_power_w']:.6f} | "
            f"{row['max_temperature_c']:.3f} | {row['sustained_output_tokens_per_second']:.6f} |"
        )
    lines += [
        "", f"12/12点均低于85°C，最高**{document['summary']['max_temperature_c']:.3f}°C**；在该稳态平均功率模型下未施加降频，持续吞吐保持基线。", "",
        "这不是完整热签核：尚未覆盖瞬态、温度依赖漏电、完整uncore/P&R、全trace反压或实测功耗。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- HotSpot输入、ptrace、floorplan和输出：`model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_air_thermal.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in results:
        print(row["configuration"], row["scenario"], f"P={row['average_power_w']:.4f} W", f"Tmax={row['max_temperature_c']:.3f} C")
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
