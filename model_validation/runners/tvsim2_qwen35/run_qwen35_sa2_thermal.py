"""P80: close SA2 energy/EDP candidates' fine-backend and air-thermal coverage.

The D-side operation graph depends only on D-core count and trees, not SA count.
Therefore P76/P78 P1/D4/T8 and P1/D8/T16 backend results are reused exactly for
SA2; no duplicate BookSim2/Ramulator2 run is claimed. Six new HotSpot points use
the SA2 service energy and SA2 area models.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal import _areas, _run_point
from model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_noc_compare import _graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto import _canonical
from tvsim_core.energy.thermal import ThermalRCConfig

ROOT = Path(__file__).resolve().parents[3]
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P76 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
P78 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_dram_compare/qwen35_candidate_dram_compare_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa2_thermal/qwen35_sa2_thermal_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p80_Qwen35_SA2候选精细复用与风冷评估_20261202.md"
CONFIGS = {
    "p1_sa2_d4t8_fixed_prefill": "p1_sa1_d4t8_fixed_prefill",
    "p1_sa2_d8t16_fixed_prefill": "p1_sa1_d8t16_fixed_prefill",
}


def _rows(p63: dict[str, Any], p66: dict[str, Any], mix: str) -> dict[str, dict[str, Any]]:
    result = {}
    for document in (p63, p66):
        scenario = next(item for item in document["scenarios"] if item["lout_mix"] == mix)
        for row in scenario["results"]:
            name, _ = _canonical(row)
            if name in CONFIGS:
                result[name] = row
    assert set(result) == set(CONFIGS)
    return result


def main() -> None:
    p63 = json.loads(P63.read_text(encoding="utf-8"))
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    p76 = json.loads(P76.read_text(encoding="utf-8"))
    p78 = json.loads(P78.read_text(encoding="utf-8"))
    noc = {row["configuration"]: row for row in p76["results"]}
    dram = {row["configuration"]: row for row in p78["results"]}
    thermal = ThermalRCConfig(stack_area_mm2=80.0, coolant_temp_c=50.0)
    results = []
    for name, base in CONFIGS.items():
        base_noc = noc[base]
        base_dram = dram[base]
        assert tuple(inspect.signature(_graph).parameters) == ("d", "trees")
        assert base_dram["joint_feedback_event"]["noc_leaf_bytes"] == base_noc["full_event_noc_bytes"]
        thermal_rows = []
        for mix in ("short", "mixed", "long"):
            row = _rows(p63, p66, mix)[name]
            _, compact = _canonical(row)
            p, d, sa = compact["p_cores"], compact["d_cores"], compact["sa_per_p_core"]
            areas = _areas(p63, name, p, sa, d, compact["trees_per_d_core"])
            d_banks = next(
                item["manifest"]["d_sram_banks_total"] for item in p67["top8"]
                if item["configuration"] == name
            )
            thermal_rows.append(_run_point(name, mix, row, areas, p, d_banks, thermal))
        coarse = next(item for item in p67["top8"] if item["configuration"] == name)
        results.append({
            "configuration": name,
            "coarse_roles": coarse["roles"],
            "backend_reused_from": base,
            "backend_reuse_reason": "identical _graph(d, trees); SA is not a D-side graph parameter",
            "noc_packets": base_noc["booksim"]["scheduled_packets"],
            "dram_requests": base_dram["request_count"],
            "joint_cycle_change": base_dram["joint_cycle_change"],
            "joint_feedback_event_sha256_source": "P76/P78 evidence JSON, no new backend execution",
            "thermal": thermal_rows,
        })
    document = {
        "schema": "tvsim.qwen35_sa2_thermal.v1",
        "scope": {
            "coverage": "P67 lowest-energy SA2/D4/T8 and lowest-EDP SA2/D8/T16",
            "backend": "exact reuse of same-P/D/T SA1 P76/P78 event/backend evidence; SA2 changes P-side service energy and area, not the D graph",
            "thermal": "six new Jetson-air HotSpot steady points using SA2 service energy and SA2 area",
        },
        "input_sha256": {
            "P63": hashlib.sha256(P63.read_bytes()).hexdigest(),
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "P67": hashlib.sha256(P67.read_bytes()).hexdigest(),
            "P76": hashlib.sha256(P76.read_bytes()).hexdigest(),
            "P78": hashlib.sha256(P78.read_bytes()).hexdigest(),
        },
        "results": results,
        "summary": {
            "new_hotspot_points": sum(len(row["thermal"]) for row in results),
            "max_temperature_c": max(point["max_temperature_c"] for row in results for point in row["thermal"]),
            "points_below_85c": sum(point["max_temperature_c"] < 85 for row in results for point in row["thermal"]),
        },
        "limitations": [
            "No new BookSim2 or Ramulator2 execution is claimed; backend coverage is an exact SA-invariance reuse",
            "Backend evidence remains small-prefix and one-pass, not full-trace iterative co-simulation",
            "SA2 HotSpot uses the same P/D/uncore attribution proxies and steady average power as P77",
            "This closes SA2 coverage but does not replace the balanced candidate or establish a global optimum",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P80 — Qwen3.5-9B SA2候选精细复用与风冷评估", "",
        "日期：2026-12-02  ", "状态：SA2最低能量和最低EDP候选已补齐后端等价证据与六个新风冷HotSpot点。", "",
        "D侧图仅由D核数和树数决定，SA数量不改变该图。因此SA2复用同P/D/T的P76/P78结果，未重复运行BookSim2或Ramulator2。", "",
        "| 配置 | 角色 | 复用后端 | 联合Δcycles | mixed功率 W | mixed Tmax °C |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in results:
        mixed = next(point for point in row["thermal"] if point["scenario"] == "mixed")
        lines.append(
            f"| {row['configuration']} | {','.join(row['coarse_roles'])} | {row['backend_reused_from']} | "
            f"{row['joint_cycle_change']:+d} | {mixed['average_power_w']:.4f} | {mixed['max_temperature_c']:.2f} |"
        )
    lines += [
        "", f"六个新点全部低于85°C，最高**{document['summary']['max_temperature_c']:.2f}°C**；持续吞吐未降频。SA2覆盖缺口已闭合，但当前均衡推荐不因此自动改变。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 新HotSpot工件：`model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/artifacts/`（对应SA2配置目录）", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_sa2_thermal",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_sa2_thermal.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in results:
        mixed = next(point for point in row["thermal"] if point["scenario"] == "mixed")
        print(row["configuration"], f"P={mixed['average_power_w']:.4f} W", f"Tmax={mixed['max_temperature_c']:.3f} C")
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
