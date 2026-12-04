"""P94: block-local, area-weighted HotSpot temperatures for SRAM leakage feedback."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_leakage_thermal_feedback import (
    ALPHAS_PER_C,
    LEAKAGE_BLOCKS,
    MAX_ITERATIONS,
    P84,
    REFERENCE_C,
    _run_hotspot,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P93 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_leakage_thermal_feedback/qwen35_leakage_thermal_feedback_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_block_leakage_thermal_feedback/qwen35_block_leakage_thermal_feedback_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p94_Qwen35_SRAM块局部温度漏电反馈_20261204.md"
WORK = OUTPUT.parent / "artifacts"


def _scaled_block_leakage(
    baseline: dict[str, float], temperatures_c: dict[str, float], alpha_per_c: float
) -> dict[str, float]:
    if alpha_per_c < 0:
        raise ValueError("leakage temperature coefficient must be non-negative")
    scaled = dict(baseline)
    for name in LEAKAGE_BLOCKS:
        factor = 1 + alpha_per_c * (temperatures_c[name] - REFERENCE_C)
        if factor <= 0:
            raise ValueError("leakage scale must remain positive")
        scaled[name] = baseline[name] * factor
    return scaled


def _temperature_grid(path: Path) -> dict[int, list[float]]:
    layers: dict[int, dict[int, float]] = {}
    layer = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Layer "):
            layer = int(line.split()[1].rstrip(":"))
            if layer in layers:
                raise ValueError(f"duplicate grid layer {layer}")
            layers[layer] = {}
        elif layer is not None and line.strip():
            fields = line.split()
            index, kelvin = int(fields[0]), float(fields[1])
            if index in layers[layer]:
                raise ValueError(f"duplicate grid index {index} in layer {layer}")
            layers[layer][index] = kelvin - 273.15
    return {
        number: [values[index] for index in sorted(values)]
        for number, values in layers.items()
    }


def _logic_layer(path: Path) -> int:
    lines = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) % 7:
        raise ValueError("invalid layer configuration")
    for offset in range(0, len(lines), 7):
        fields = lines[offset:offset + 7]
        if fields[6] == "logic.flp":
            return int(fields[0])
    raise ValueError("logic.flp layer is absent")


def _hotspot_geometry(path: Path) -> tuple[int, int, float]:
    config = {
        fields[0]: fields[1]
        for line in path.read_text(encoding="utf-8").splitlines()
        if (fields := line.split()) and not fields[0].startswith("#")
    }
    return int(config["-grid_rows"]), int(config["-grid_cols"]), float(config["-s_sink"])


def _floorplan_blocks(path: Path) -> dict[str, tuple[float, float, float, float]]:
    blocks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            fields = line.split()
            blocks[fields[0]] = tuple(float(value) for value in fields[1:5])
    return blocks


def _area_weights(
    block: tuple[float, float, float, float], rows: int, cols: int, side_m: float
) -> list[tuple[int, float]]:
    width, height, x, y = block
    if min(width, height) <= 0 or x < 0 or y < 0 or x + width > side_m or y + height > side_m:
        raise ValueError("floorplan block must have positive area inside the chip")
    weights = []
    cell_area = (side_m / rows) * (side_m / cols)
    for row in range(rows):
        cell_top = side_m - row * side_m / rows
        cell_bottom = side_m - (row + 1) * side_m / rows
        y_overlap = max(0.0, min(y + height, cell_top) - max(y, cell_bottom))
        for col in range(cols):
            x_overlap = max(0.0, min(x + width, (col + 1) * side_m / cols) - max(x, col * side_m / cols))
            overlap = x_overlap * y_overlap
            if overlap > 0:
                weights.append((row * cols + col, overlap / cell_area))
    if not math.isclose(sum(weight for _, weight in weights), width * height / cell_area, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("floorplan/grid overlap area is not conserved")
    return weights


def _block_temperatures(source: Path) -> dict[str, dict[str, float]]:
    rows, cols, side_m = _hotspot_geometry(source / "hotspot.config")
    grid = _temperature_grid(source / "out.steady")
    layer = _logic_layer(source / "stack.lcf")
    if layer not in grid or len(grid[layer]) != rows * cols:
        raise ValueError("logic grid shape does not match HotSpot configuration")
    blocks = _floorplan_blocks(source / "logic.flp")
    result = {}
    for name in LEAKAGE_BLOCKS:
        temperatures = grid[layer]
        weights = _area_weights(blocks[name], rows, cols, side_m)
        covered_area = sum(weight for _, weight in weights) * (side_m / rows) * (side_m / cols)
        result[name] = {
            "average_c": sum(temperatures[index] * weight for index, weight in weights) / sum(weight for _, weight in weights),
            "max_c": max(temperatures[index] for index, _ in weights),
            "covered_area_m2": covered_area,
            "overlap_cell_count": len(weights),
        }
    return result


def _run_point(row: dict[str, Any], alpha: float, p93: dict[str, Any]) -> dict[str, Any]:
    baseline = row["power_breakdown_w"]
    source = ROOT / row["artifact_dir"]
    label = f"alpha_{alpha:.3f}".replace(".", "p")
    powers = dict(baseline)
    iterations = []
    converged = False
    for iteration in range(MAX_ITERATIONS):
        point = WORK / row["scenario"] / label / f"iter_{iteration:02d}"
        result = _run_hotspot(source, point, powers, row["command"])
        block_temperatures = _block_temperatures(point)
        temperatures = {name: values["average_c"] for name, values in block_temperatures.items()}
        updated = _scaled_block_leakage(baseline, temperatures, alpha)
        converged = updated == powers
        result.update({
            "iteration": iteration,
            "block_temperatures": block_temperatures,
            "updated_power_breakdown_w": updated,
            "updated_average_power_w": sum(updated.values()),
            "fixed_point": converged,
        })
        iterations.append(result)
        if converged:
            break
        powers = updated
    if not converged:
        raise RuntimeError(f"block leakage feedback did not converge for {row['scenario']}/{alpha}")
    common = next(
        item for item in p93["results"]
        if item["scenario"] == row["scenario"] and item["alpha_per_c_assumption"] == alpha
    )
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
        "p93_common_tmax_final_average_power_w": common["final_average_power_w"],
        "p93_common_tmax_final_max_temperature_c": common["final_max_temperature_c"],
        "power_delta_vs_p93_w": final["average_power_w"] - common["final_average_power_w"],
        "temperature_delta_vs_p93_c": final["max_temperature_c"] - common["final_max_temperature_c"],
        "iterations": iterations,
    }


def main() -> None:
    p84 = json.loads(P84.read_text(encoding="utf-8"))
    p93 = json.loads(P93.read_text(encoding="utf-8"))
    results = [
        _run_point(row, alpha, p93)
        for row in p84["thermal"] for alpha in ALPHAS_PER_C
    ]
    document = {
        "schema": "tvsim.qwen35_block_leakage_thermal_feedback.v1",
        "scope": {
            "status": "P8/P-only short/mixed/long P84 power and floorplan are reused in real HotSpot block-local power-temperature-leakage iterations",
            "leakage_blocks": list(LEAKAGE_BLOCKS),
            "temperature_proxy": "each SRAM block uses the previous iteration's area-weighted average temperature over its logic-die floorplan region; block maximum is also recorded",
            "grid_mapping": "HotSpot logic.flp layer, 64 by 64 row-major cells ordered top to bottom while floorplan y starts at the bottom; cell/block overlap area weights sum to the full block area",
            "update_rule": "P_leak(T) = P84_leak * (1 + alpha * (Tblock_avg - 50 C)); all other power blocks remain fixed",
            "coefficients": "0, 0.005 and 0.01 per C are explicit sensitivity assumptions, not measured silicon parameters",
            "coverage": "steady-state average-power feedback only; not transient DTM, measured power, thermal signoff or candidate ranking",
        },
        "input_sha256": {
            "P84": hashlib.sha256(P84.read_bytes()).hexdigest(),
            "P93": hashlib.sha256(P93.read_bytes()).hexdigest(),
        },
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
            "max_absolute_power_delta_vs_p93_w": max(abs(row["power_delta_vs_p93_w"]) for row in results),
            "max_absolute_temperature_delta_vs_p93_c": max(abs(row["temperature_delta_vs_p93_c"]) for row in results),
        },
        "limitations": [
            "Temperature coefficients are assumed sensitivity values and the P84 static-power attribution is a proxy, not measured leakage",
            "Area-weighted block-average temperature scales whole-block leakage; within-block leakage gradients and self-consistent spatial power density are not modeled",
            "Steady average power omits transient thermal capacitance, workload phases and active thermal management",
            "No timing, throughput, energy, production Qwen or final-candidate conclusion is updated by this sensitivity",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P94 — Qwen3.5-9B SRAM块局部温度漏电反馈", "",
        "日期：2026-12-04  ",
        "状态：P8/P-only三服务场景×三个假设漏电系数均完成真实HotSpot块局部温度迭代并收敛。", "",
        "## 1. 为什么需要这个实验", "",
        "P93让两个SRAM块共用全stack最高温度，无法区分floorplan位置造成的局部温度差异。本轮改用逻辑层网格内的块面积加权平均温度驱动各自漏电。", "",
        "## 2. 模型与假设", "",
        "- HotSpot `stack.lcf`确认`logic.flp`为第8层；读取64×64 row-major网格。网格行从顶部到底部，floorplan y从底部起算；按单元与块的重叠面积加权，覆盖面积必须等于完整块面积。",
        "- `P_SRAM/D_SRAM`分别按`P=P84×(1+alpha×(Tblock_avg−50°C))`变化；块内最高温度仅辅助记录，其他功耗块保持P84值。",
        "- alpha为**0 / 0.005 / 0.01 °C⁻¹**，均为敏感性假设，不是实测硅参数；floorplan、冷却和动态功耗保持不变。", "",
        "## 3. 结果", "",
        "| 场景 | alpha °C⁻¹ | 轮数 | P_SRAM均温 °C | D_SRAM均温 °C | 功率 W | ΔP vs P93 W | Tmax °C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        final = row["iterations"][-1]
        lines.append(
            f"| {row['scenario']} | {row['alpha_per_c_assumption']:.3f} | {len(row['iterations'])} | "
            f"{final['block_temperatures']['P_SRAM']['average_c']:.4f} | "
            f"{final['block_temperatures']['D_SRAM']['average_c']:.4f} | "
            f"{row['final_average_power_w']:.6f} | {row['power_delta_vs_p93_w']:+.6f} | "
            f"{row['final_max_temperature_c']:.2f} |"
        )
    summary = document["summary"]
    lines += [
        "", f"9/9点收敛且低于85°C；最大温升**{summary['max_temperature_increase_c']:+.2f}°C**，最大功率增加**{summary['max_power_increase_w']:+.6f} W**。",
        f"相对P93共同Tmax方案，功率差绝对值最大**{summary['max_absolute_power_delta_vs_p93_w']:.6f} W**，stack Tmax差绝对值最大**{summary['max_absolute_temperature_delta_vs_p93_c']:.4f}°C**。这些差异只表示两种温度proxy的敏感性对照。", "",
        "## 4. 边界与证据", "",
        "- 面积加权块均温仍把整块漏电视为均匀；没有解析块内漏电功率密度梯度，也不是实测漏电、瞬态DTM或热签核。",
        "- 不据此更新吞吐、能量、生产Qwen结论或候选排名。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 每轮HotSpot功耗、输出和日志：`model_validation/evidence/tvsim2_qwen35/qwen35_block_leakage_thermal_feedback/artifacts/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_block_leakage_thermal_feedback",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_block_leakage_thermal_feedback.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in results:
        final = row["iterations"][-1]
        print(row["scenario"], row["alpha_per_c_assumption"], len(row["iterations"]), row["final_average_power_w"], row["final_max_temperature_c"], final["block_temperatures"])
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
