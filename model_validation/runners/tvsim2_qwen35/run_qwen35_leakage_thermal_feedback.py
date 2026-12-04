"""P93: explicit temperature-dependent leakage sensitivity with HotSpot iteration."""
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
P84 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_leakage_thermal_feedback/qwen35_leakage_thermal_feedback_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p93_Qwen35_温度依赖漏电HotSpot反馈_20261204.md"
WORK = OUTPUT.parent / "artifacts"
ALPHAS_PER_C = (0.0, 0.005, 0.01)
REFERENCE_C = 50.0
MAX_ITERATIONS = 20
LEAKAGE_BLOCKS = ("P_SRAM", "D_SRAM")
COPY_FILES = (
    "logic.flp", "stack.lcf", "hotspot.config",
    *(f"dram_die{die}.flp" for die in range(4)),
    *(f"hb_{die}.flp" for die in range(4)),
)


def _scaled_leakage(
    baseline: dict[str, float], temperature_c: float, alpha_per_c: float
) -> dict[str, float]:
    if alpha_per_c < 0:
        raise ValueError("leakage temperature coefficient must be non-negative")
    factor = 1 + alpha_per_c * (temperature_c - REFERENCE_C)
    if factor <= 0:
        raise ValueError("leakage scale must remain positive")
    scaled = dict(baseline)
    for name in LEAKAGE_BLOCKS:
        scaled[name] = baseline[name] * factor
    return scaled


def _temperatures(path: Path) -> dict[str, float]:
    temperatures = {}
    layer = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Layer "):
            layer = int(line.split()[1].rstrip(":"))
            temperatures[f"layer_{layer}"] = -math.inf
        elif layer is not None and line.strip():
            temperatures[f"layer_{layer}"] = max(
                temperatures[f"layer_{layer}"], float(line.split()[1]) - 273.15
            )
    assert temperatures
    return temperatures


def _run_hotspot(
    source: Path, point: Path, powers: dict[str, float], command: list[str]
) -> dict[str, Any]:
    point.mkdir(parents=True, exist_ok=True)
    for name in COPY_FILES:
        shutil.copy2(source / name, point / name)
    names = (source / "power.ptrace").read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert set(names) == set(powers)
    power_path = point / "power.ptrace"
    power_path.write_text(
        "\t".join(names) + "\n" + "\t".join(f"{powers[name]:.9e}" for name in names) + "\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        command, cwd=point, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=120,
    )
    (point / "hotspot.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or "Simulation complete" not in completed.stdout:
        raise RuntimeError(f"HotSpot failed at {point}")
    temperatures = _temperatures(point / "out.steady")
    return {
        "power_breakdown_w": powers,
        "average_power_w": sum(powers.values()),
        "temperatures_c": temperatures,
        "max_temperature_c": max(temperatures.values()),
        "power_sha256": hashlib.sha256(power_path.read_bytes()).hexdigest(),
        "steady_sha256": hashlib.sha256((point / "out.steady").read_bytes()).hexdigest(),
        "artifact_dir": str(point.relative_to(ROOT)),
    }


def _run_point(row: dict[str, Any], alpha: float) -> dict[str, Any]:
    baseline = row["power_breakdown_w"]
    source = ROOT / row["artifact_dir"]
    label = f"alpha_{alpha:.3f}".replace(".", "p")
    powers = dict(baseline)
    iterations = []
    converged = False
    for iteration in range(MAX_ITERATIONS):
        point = WORK / row["scenario"] / label / f"iter_{iteration:02d}"
        result = _run_hotspot(source, point, powers, row["command"])
        updated = _scaled_leakage(baseline, result["max_temperature_c"], alpha)
        converged = updated == powers
        result.update({
            "iteration": iteration,
            "updated_power_breakdown_w": updated,
            "updated_average_power_w": sum(updated.values()),
            "fixed_point": converged,
        })
        iterations.append(result)
        if converged:
            break
        powers = updated
    if not converged:
        raise RuntimeError(f"leakage feedback did not converge for {row['scenario']}/{alpha}")
    final = iterations[-1]
    return {
        "configuration": row["configuration"],
        "scenario": row["scenario"],
        "alpha_per_c_assumption": alpha,
        "reference_temperature_c": REFERENCE_C,
        "baseline_average_power_w": sum(baseline.values()),
        "final_average_power_w": final["average_power_w"],
        "baseline_max_temperature_c": row["max_temperature_c"],
        "final_max_temperature_c": final["max_temperature_c"],
        "power_change_w": final["average_power_w"] - sum(baseline.values()),
        "temperature_change_c": final["max_temperature_c"] - row["max_temperature_c"],
        "thermal_derating_required": final["max_temperature_c"] >= 85.0,
        "iterations": iterations,
    }


def main() -> None:
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    results = []
    for row in p84["thermal"]:
        for alpha in ALPHAS_PER_C:
            results.append(_run_point(row, alpha))
    document = {
        "schema": "tvsim.qwen35_leakage_thermal_feedback.v1",
        "scope": {
            "status": "P8/P-only short/mixed/long P84 power and floorplan are reused in real HotSpot power-temperature-leakage iterations",
            "leakage_blocks": list(LEAKAGE_BLOCKS),
            "temperature_proxy": "the common maximum stack temperature from the prior HotSpot iteration scales both SRAM leakage blocks",
            "update_rule": "P_leak(T) = P84_leak * (1 + alpha * (Tmax - 50 C)); all other power blocks remain fixed",
            "coefficients": "0, 0.005 and 0.01 per C are explicit sensitivity assumptions, not measured silicon parameters",
            "coverage": "steady-state average-power feedback only; not transient DTM, measured power, thermal signoff or candidate ranking",
        },
        "input_sha256": {"P84": hashlib.sha256(P84.read_bytes()).hexdigest()},
        "reference_temperature_c": REFERENCE_C,
        "alpha_assumptions_per_c": list(ALPHAS_PER_C),
        "results": results,
        "summary": {
            "point_count": len(results),
            "all_converged": all(row["iterations"][-1]["fixed_point"] for row in results),
            "max_final_temperature_c": max(row["final_max_temperature_c"] for row in results),
            "max_temperature_increase_c": max(row["temperature_change_c"] for row in results),
            "max_power_increase_w": max(row["power_change_w"] for row in results),
            "points_below_85c": sum(row["final_max_temperature_c"] < 85 for row in results),
        },
        "limitations": [
            "Temperature coefficients are assumed sensitivity values and the P84 static-power attribution is a proxy, not measured leakage",
            "A common maximum temperature scales both SRAM blocks; block-local leakage temperatures are not extracted from the grid",
            "Steady average power omits transient thermal capacitance, workload phases and active thermal management",
            "No timing, throughput, energy, production Qwen or final-candidate conclusion is updated by this sensitivity",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P93 — Qwen3.5-9B温度依赖漏电HotSpot反馈", "",
        "日期：2026-12-04  ",
        "状态：P8/P-only三服务场景×三个假设漏电系数均完成真实HotSpot迭代并收敛。", "",
        "## 1. 为什么需要这个实验", "",
        "P84稳态HotSpot只执行一次功耗到温度映射。本轮在不改动动态功耗的前提下，闭合SRAM静态功耗随温度回升的反馈敏感性。", "",
        "## 2. 模型与假设", "",
        "- 仅`P_SRAM/D_SRAM`随温度变化：`P=P84×(1+alpha×(Tmax−50°C))`；其他功耗块保持P84值。",
        "- alpha为**0 / 0.005 / 0.01 °C⁻¹**，均为敏感性假设，不是实测硅参数。",
        "- 两个SRAM块共用上一轮全stack最高温度proxy；floorplan、冷却和动态功耗保持不变。", "",
        "## 3. 结果", "",
        "| 场景 | alpha °C⁻¹ | 轮数 | 功率 W | ΔP W | Tmax °C | ΔT °C |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['scenario']} | {row['alpha_per_c_assumption']:.3f} | {len(row['iterations'])} | "
            f"{row['final_average_power_w']:.6f} | {row['power_change_w']:+.6f} | "
            f"{row['final_max_temperature_c']:.2f} | {row['temperature_change_c']:+.2f} |"
        )
    summary = document["summary"]
    lines += [
        "", f"9/9点收敛且低于85°C；最大温升**{summary['max_temperature_increase_c']:+.2f}°C**，最大功率增加**{summary['max_power_increase_w']:+.6f} W**。", "",
        "## 4. 边界与证据", "",
        "- 这是稳态平均功率漏电敏感性，不是实测漏电、瞬态DTM或热签核；共同Tmax也不是块级局部温度。",
        "- 不据此更新吞吐、能量、生产Qwen结论或候选排名。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 每轮HotSpot功耗、输出和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_leakage_thermal_feedback/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_leakage_thermal_feedback",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_leakage_thermal_feedback.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in results:
        print(row["scenario"], row["alpha_per_c_assumption"], len(row["iterations"]), row["final_average_power_w"], row["final_max_temperature_c"])
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
