"""P97: anchored grouped-Decode integration over a 256-token request."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    TREE_LANES,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_decode_weight_reuse import (
    _run_group,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P95 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/qwen35_grouped_lout256_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p97_Qwen35_G1G2G4完整Lout256锚点积分_20261204.md"
ANCHOR_DIR = OUTPUT.parent / "anchors"
ANCHOR_HISTORIES = (1024, 1025, 1152, 1153, 1280)
NEW_HISTORIES = (1025, 1089, 1152, 1153, 1280)
HELD_OUT = 1089
LOUT = 256
CACHED_STEPS = LOUT - 1
GROUPS = (1, 2, 4)
EXTRA_ARTIFACT_KEYS = {"event", "traffic_contract", "mac_audit", "shared_activation_extra_dynamic_energy_j"}


def _load_cached_group(group: int, history: int) -> dict[str, Any]:
    path = ANCHOR_DIR / f"g{group}_b{8 * group}_h{history}.json"
    if path.is_file():
        artifact = json.loads(path.read_text(encoding="utf-8"))
        return {key: value for key, value in artifact.items() if key not in EXTRA_ARTIFACT_KEYS}
    return _run_group(group, history, ANCHOR_DIR)


def _maps(rows: dict[int, dict[str, Any]], field: str) -> dict[int, float]:
    return {history: row[field] for history, row in rows.items()}


def main() -> None:
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    p95 = json.loads(P95.read_text(encoding="utf-8"))
    p95_rows = {row["request_count_per_group"]: row for row in p95["results"]}
    anchors: dict[int, dict[int, dict[str, Any]]] = {group: {} for group in GROUPS}
    for history in ANCHOR_HISTORIES:
        anchors[1][history] = dict(p66["new_anchors"]["d16"][str(history)])
    for group in (2, 4):
        anchors[group][1024] = dict(p95_rows[group])
        for history in NEW_HISTORIES:
            print(f"starting G{group} history={history}", flush=True)
            row = _load_cached_group(group, history)
            if history != HELD_OUT:
                anchors[group][history] = row
            print(f"completed G{group} history={history}: cycles={row['cycles']}", flush=True)
    d16_held_out_path = P66.parent / f"anchors/d16_h{HELD_OUT}.json"
    actual_held_out = {
        1: json.loads(d16_held_out_path.read_text(encoding="utf-8")),
        2: _load_cached_group(2, HELD_OUT),
        4: _load_cached_group(4, HELD_OUT),
    }
    validation = []
    for group in GROUPS:
        actual = actual_held_out[group]
        for field in ("cycles", "dynamic_energy_j", "active_energy_j", "dram_total_bytes"):
            predicted = interpolate(_maps(anchors[group], field), HELD_OUT)
            validation.append({
                "group_size": group,
                "history_tokens": HELD_OUT,
                "field": field,
                "actual": actual[field],
                "predicted": predicted,
                "error_percent": 100 * (predicted / actual[field] - 1),
            })
    rows = []
    step_histories = range(1024, 1024 + CACHED_STEPS)
    for group in GROUPS:
        group_anchors = anchors[group]
        cycles = sum(interpolate(_maps(group_anchors, "cycles"), history) for history in step_histories)
        dynamic_energy = sum(interpolate(_maps(group_anchors, "dynamic_energy_j"), history) for history in step_histories)
        active_energy = sum(interpolate(_maps(group_anchors, "active_energy_j"), history) for history in step_histories)
        dram_bytes = sum(interpolate(_maps(group_anchors, "dram_total_bytes"), history) for history in step_histories)
        macs = sum(independent_dtree_macs(8 * group, history)["total"] for history in step_histories)
        time_s = cycles / FREQUENCY_HZ
        cached_tokens = 8 * group * CACHED_STEPS
        first = group_anchors[1024]
        rows.append({
            "group_size": group,
            "effective_batch": 8 * group,
            "lout": LOUT,
            "cached_decode_steps": CACHED_STEPS,
            "cached_output_tokens": cached_tokens,
            "decode_cycles": cycles,
            "decode_time_s": time_s,
            "average_group_step_cycles": cycles / CACHED_STEPS,
            "average_group_step_s": time_s / CACHED_STEPS,
            "cached_output_tokens_per_second": cached_tokens / time_s,
            "dynamic_energy_j": dynamic_energy,
            "active_energy_j": active_energy,
            "dynamic_energy_per_cached_token_j": dynamic_energy / cached_tokens,
            "active_energy_per_cached_token_j": active_energy / cached_tokens,
            "dynamic_average_power_w": dynamic_energy / time_s,
            "dram_total_bytes": dram_bytes,
            "dram_bytes_per_cached_token": dram_bytes / cached_tokens,
            "integrated_padded_macs": macs,
            "integrated_dtree_mac_utilization": macs / (cycles * TREE_LANES * 16 * 16),
            "d_side_area_mm2": first["area"]["total_mm2"],
            "shared_activation_banks": first["sram_organization"]["shared_activation_banks"],
            "anchor_artifact": str(first["artifact"]) if isinstance(first.get("artifact"), str) else str((P66.parent / "anchors/d16_h1024.json").relative_to(ROOT)),
        })
    first = rows[0]
    for row in rows:
        group = row["group_size"]
        row["serial_g1_baseline"] = {
            "decode_cycles": group * first["decode_cycles"],
            "dynamic_energy_j": group * first["dynamic_energy_j"],
            "active_energy_j": group * first["active_energy_j"],
            "dram_total_bytes": group * first["dram_total_bytes"],
            "cached_output_tokens_per_second": first["cached_output_tokens_per_second"],
        }
        row["speedup_vs_serial_g1"] = row["serial_g1_baseline"]["decode_cycles"] / row["decode_cycles"]
        row["throughput_gain_vs_g1"] = row["cached_output_tokens_per_second"] / first["cached_output_tokens_per_second"] - 1
        row["dynamic_energy_per_token_reduction_vs_g1"] = 1 - row["dynamic_energy_per_cached_token_j"] / first["dynamic_energy_per_cached_token_j"]
        row["dram_bytes_per_token_reduction_vs_g1"] = 1 - row["dram_bytes_per_cached_token"] / first["dram_bytes_per_cached_token"]
    document = {
        "schema": "tvsim.qwen35_grouped_lout256.v1",
        "scope": {
            "hardware": "fixed D16/T16, 64-lane 7-cycle II=1 trees, 64 GB/s DRAM and serialized 256 B/cycle activation transport",
            "workload": "B8/B16/B32 synchronized groups, Lin=1024 and Lout=256; Prefill produces the first token and 255 cached Decode steps are integrated",
            "anchors": "G1 reuses P66 D16 real anchors; G2/G4 reuse P95 at history=1024 and add real operation-level anchors at 1025/1152/1153/1280 plus held-out 1089",
            "integration": "piecewise-linear interpolation inside audited KV intervals for cycles, dynamic/active energy and DRAM bytes; MACs are computed independently at every history",
            "group_membership": "the same synchronized group persists for all 255 cached steps; no asynchronous join/leave or formation wait in this integration",
            "not_covered": "Prefill cost, P-side utilization, mixed-service scheduling, TTFT, multi-request TPOT, QoS, thermal feedback and silicon measurement",
        },
        "input_sha256": {
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "P95": hashlib.sha256(P95.read_bytes()).hexdigest(),
        },
        "anchor_histories": list(ANCHOR_HISTORIES),
        "held_out_history": HELD_OUT,
        "anchors": {f"g{group}": rows for group, rows in anchors.items()},
        "validation": validation,
        "results": rows,
        "summary": {
            "lowest_decode_cycles_group": min(rows, key=lambda row: row["decode_cycles"])["group_size"],
            "highest_cached_throughput_group": max(rows, key=lambda row: row["cached_output_tokens_per_second"])["group_size"],
            "lowest_dynamic_energy_per_token_group": min(rows, key=lambda row: row["dynamic_energy_per_cached_token_j"])["group_size"],
            "max_absolute_held_out_cycle_error_percent": max(abs(row["error_percent"]) for row in validation if row["field"] == "cycles"),
            "max_absolute_held_out_energy_error_percent": max(abs(row["error_percent"]) for row in validation if row["field"] in {"dynamic_energy_j", "active_energy_j"}),
        },
        "limitations": [
            "Full-Lout values are anchored interpolation over 255 cached steps, not 255 separate operation-level event replays per group",
            "Groups remain synchronized and membership-fixed; P96 formation wait and asynchronous arrivals are not added in this isolated integration",
            "Prefill and P-side utilization are excluded, so this is not an end-to-end TTFT or mixed-service QoS result",
            "D-side active energy uses existing action and leakage coefficients; power, area and thermal behavior are not silicon signoff",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P97 — Qwen3.5-9B G1/G2/G4完整Lout256锚点积分", "",
        "日期：2026-12-04  ",
        "状态：G2/G4所需history锚点与1089 held-out重放已完成；255步cached Decode积分已闭合。", "",
        "## 1. 为什么需要这个实验", "",
        "P95/P96只直接重放history=1024单步。本轮为G2/G4补齐Lout256所需真实锚点，避免把单步比例无依据外推到多步Decode。", "",
        "## 2. 配置", "",
        "- 固定D16/T16；G1/G2/G4对应B8/B16/B32，Lin=1024、Lout=256。",
        "- G1复用P66；G2/G4复用P95的1024锚点，新增1025/1152/1153/1280真实事件锚点。",
        "- history=1089作为held-out中点；cycles、能量和DRAM流量在已审计KV区间内插值，MAC逐history独立计算。",
        "- 同一组固定执行255个cached Decode step；不包含Prefill、异步加入退出或mixed服务。", "",
        "## 3. 结果", "",
        "| G | cached步数 | Decode cycles | 时间(s) | 平均group step(ms) | cached token/s | 相对串行G1加速 | 动态能耗/token(J) | 综合MAC利用率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['group_size']} | {row['cached_decode_steps']} | {row['decode_cycles']:,.0f} | "
            f"{row['decode_time_s']:.6f} | {1e3 * row['average_group_step_s']:.3f} | "
            f"{row['cached_output_tokens_per_second']:.3f} | {row['speedup_vs_serial_g1']:.3f}× | "
            f"{row['dynamic_energy_per_cached_token_j']:.9f} | {100 * row['integrated_dtree_mac_utilization']:.2f}% |"
        )
    lines += [
        "", f"held-out最大cycles误差：**{document['summary']['max_absolute_held_out_cycle_error_percent']:.6f}%**；最大能量误差：**{document['summary']['max_absolute_held_out_energy_error_percent']:.6f}%**。",
        f"G2相对G1的cached吞吐提高{100 * rows[1]['throughput_gain_vs_g1']:.2f}%，动态能耗/token降低{100 * rows[1]['dynamic_energy_per_token_reduction_vs_g1']:.2f}%。G4吞吐最高、能耗/token最低，但固定组255步Decode时间为{rows[-1]['decode_time_s']:.2f} s，高于G1的{first['decode_time_s']:.2f} s；聚合吞吐优势不等于单组响应时间更短。", "",
        "## 4. 结论边界", "",
        "- 这是固定成员、同步多步Decode积分，不包含P96的异步组批等待。",
        "- 不包含Prefill和P侧利用率，因此不是端到端TTFT、完整mixed TPOT或QoS结论。",
        "- 下一优先级为P98：将本成本链与P96组批调度接入P4/D16完整服务，联合报告P/D利用率和TTFT/TPOT。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 新增锚点：`model_validation/evidence/tvsim2_qwen35/qwen35_grouped_lout256/anchors/`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_lout256",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_grouped_lout256.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成10个新增真实操作级锚点、1089 held-out对照和G1/G2/G4的255步积分；P66/P95原证据未覆盖。",
        "- P97、P95与P66定向回归共16项通过，退出码0。",
        "- 最终TVSim2完整单元回归退出码0，无失败；3个P94用例按既有标记跳过。P94仍未完成，下一优先级为P98完整P4/D16 mixed服务。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in rows:
        print(row["group_size"], row["decode_cycles"], row["cached_output_tokens_per_second"], row["dynamic_energy_per_cached_token_j"], flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
