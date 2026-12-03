"""P68: coarse interpolation versus real-event Decode ranking on Top8 paths.

The coarse values are piecewise-linear predictions from the original 17-anchor
sets. Fine values are the already generated held-out operation-level event
anchors at h=1089/1985, which were not interpolation inputs. This validates
single-step Decode ranking only; it is not a BookSim2/Ramulator2 or full-service
replay.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_coarse_fine_rank/qwen35_coarse_fine_rank_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p68_Qwen35_Top8粗细Decode排序校验_20261202.md"
HISTORIES = (1089, 1985)
METRICS = ("cycles", "active_energy_j", "decode_local_edp_j_s")

PATHS = {
    "d4t8": {
        "document": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json",
        "group": "new_anchors", "key": "8",
        "actual": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/anchors/d4_t8_h{history}.json",
    },
    "d8t16": {
        "document": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json",
        "group": "anchors", "key": "d8",
        "actual": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/anchors/d8_h{history}.json",
    },
    "d12t16": {
        "document": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json",
        "group": "new_anchors", "key": "d12",
        "actual": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/anchors/d12_h{history}.json",
    },
    "d16t16": {
        "document": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json",
        "group": "new_anchors", "key": "d16",
        "actual": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/anchors/d16_h{history}.json",
    },
    "p8_sa2": {
        "document": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json",
        "group": "decode_anchor_summary", "key": "p8_sa2",
        "actual": ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/anchors/decode_p8_sa2_h{history}.json",
    },
}

REPRESENTED = {
    "d4t8": ["p1_sa1_d4t8_fixed_prefill", "p1_sa2_d4t8_fixed_prefill"],
    "d8t16": [
        "p1_sa1_d8t16_fixed_prefill", "p1_sa2_d8t16_fixed_prefill",
        "p2_sa1_d8t16_fixed_prefill", "p4_sa1_d8t16_fixed_prefill",
    ],
    "d12t16": ["p4_sa1_d12t16_fixed_prefill"],
    "d16t16": ["p4_sa1_d16t16_fixed_prefill"],
    "p8_sa2": ["p8_sa2_d4t8_p_only_fair"],
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _spearman(coarse: dict[str, float], fine: dict[str, float]) -> float:
    names = sorted(coarse)
    coarse_order = sorted(names, key=lambda name: (coarse[name], name))
    fine_order = sorted(names, key=lambda name: (fine[name], name))
    coarse_rank = {name: rank for rank, name in enumerate(coarse_order)}
    fine_rank = {name: rank for rank, name in enumerate(fine_order)}
    # No tied values occur in the audited cycle/active-energy/EDP lists.
    assert len(set(coarse.values())) == len(names)
    assert len(set(fine.values())) == len(names)
    numerator = sum((coarse_rank[name] - fine_rank[name]) ** 2 for name in names)
    count = len(names)
    return 1 - 6 * numerator / (count * (count * count - 1))


def _inversions(coarse: dict[str, float], fine: dict[str, float]) -> int:
    names = sorted(coarse)
    return sum(
        (coarse[one] - coarse[two]) * (fine[one] - fine[two]) < 0
        for index, one in enumerate(names) for two in names[index + 1:]
    )


def main() -> None:
    p67 = _load(P67)
    top8 = set(p67["selection"]["configurations"])
    control = p67["selection"]["control_configuration"]
    represented = {name for names in REPRESENTED.values() for name in names}
    assert top8 | {control} == represented

    source_documents = {name: _load(spec["document"]) for name, spec in PATHS.items()}
    rows = []
    for history in HISTORIES:
        for path_name, spec in PATHS.items():
            source = source_documents[path_name]
            anchors = {
                int(anchor): row
                for anchor, row in source[spec["group"]][spec["key"]].items()
            }
            assert history not in anchors
            actual_path = Path(str(spec["actual"]).format(history=history))
            actual = _load(actual_path)
            predicted = {
                metric: interpolate({anchor: row[metric] for anchor, row in anchors.items()}, history)
                for metric in ("cycles", "active_energy_j")
            }
            predicted["decode_local_edp_j_s"] = (
                predicted["cycles"] / FREQUENCY_HZ * predicted["active_energy_j"]
            )
            actual_values = {
                "cycles": actual["cycles"],
                "active_energy_j": actual["active_energy_j"],
            }
            actual_values["decode_local_edp_j_s"] = (
                actual["cycles"] / FREQUENCY_HZ * actual["active_energy_j"]
            )
            rows.append({
                "decode_path": path_name,
                "represented_configurations": REPRESENTED[path_name],
                "history_tokens": history,
                "actual_path": str(actual_path.relative_to(ROOT)),
                "predicted": predicted,
                "actual": actual_values,
                "error_percent": {
                    metric: 100 * (predicted[metric] / actual_values[metric] - 1)
                    for metric in METRICS
                },
            })

    rankings = []
    for history in HISTORIES:
        subset = [row for row in rows if row["history_tokens"] == history]
        for metric in METRICS:
            coarse = {row["decode_path"]: row["predicted"][metric] for row in subset}
            fine = {row["decode_path"]: row["actual"][metric] for row in subset}
            coarse_order = sorted(coarse, key=lambda name: coarse[name])
            fine_order = sorted(fine, key=lambda name: fine[name])
            rankings.append({
                "history_tokens": history,
                "metric": metric,
                "coarse_order": coarse_order,
                "fine_order": fine_order,
                "spearman": _spearman(coarse, fine),
                "pairwise_inversions": _inversions(coarse, fine),
                "top1_retained": coarse_order[0] == fine_order[0],
                "top3_retention": len(set(coarse_order[:3]) & set(fine_order[:3])) / 3,
            })

    input_paths = [P67, *(spec["document"] for spec in PATHS.values())]
    document = {
        "schema": "tvsim.qwen35_coarse_fine_rank.v1",
        "scope": {
            "coarse": "piecewise-linear interpolation from each original 17-anchor set",
            "fine": "existing held-out real operation-level event anchors at h=1089/1985",
            "coverage": "five distinct Decode paths representing all Top8 configurations plus the P67 control",
            "metrics": "single-step cycles, active energy and decode-local active EDP at 500 MHz",
            "control_note": "P4/SA1/D8/T16 control shares the D8/T16 Decode path and adds no independent decode anchor",
        },
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in input_paths
        },
        "represented_configurations": REPRESENTED,
        "results": rows,
        "rankings": rankings,
        "summary": {
            "decode_paths": len(PATHS),
            "heldout_points_per_path": len(HISTORIES),
            "max_abs_cycle_error_percent": max(abs(row["error_percent"]["cycles"]) for row in rows),
            "max_abs_active_energy_error_percent": max(abs(row["error_percent"]["active_energy_j"]) for row in rows),
            "max_abs_decode_local_edp_error_percent": max(abs(row["error_percent"]["decode_local_edp_j_s"]) for row in rows),
            "min_spearman": min(row["spearman"] for row in rankings),
            "total_pairwise_inversions": sum(row["pairwise_inversions"] for row in rankings),
            "top1_retention": sum(row["top1_retained"] for row in rankings) / len(rankings),
            "mean_top3_retention": sum(row["top3_retention"] for row in rankings) / len(rankings),
        },
        "limitations": [
            "This is a single-step Decode interpolation-versus-event check, not full-Lout or multi-request fine replay",
            "Five paths are distinct hardware/scheduling paths; several Top8 rows intentionally share the same D-side anchors",
            "Decode-local active EDP is not the P50-P67 full-service EDP and excludes whole-timeline idle terms",
            "No new BookSim2, Ramulator2, RTL, silicon or thermal result is claimed",
        ],
    }
    _write(OUTPUT, document)

    summary = document["summary"]
    lines = [
        "# P68 — Qwen3.5-9B Top8粗细Decode排序校验", "",
        "日期：2026-12-02  ", "状态：完成五条不同Decode路径在h=1089/1985的插值预测—真实操作级事件对照，覆盖全部Top8及P67 control。", "",
        "## 1. 校验方法", "",
        "- 粗模型：每个路径原17个锚点的分段线性插值；held-out历史点不参与插值输入。",
        "- 精细对照：已有held-out真实操作级事件锚点；本周期不重复运行这些事件。",
        "- 指标：单步cycles、active energy和Decode-local active EDP。最后一项不是完整服务EDP。",
        "- D8/T16路径同时代表三个Top8配置和P4/SA1/D8/T16 control，因此control不增加独立Decode锚点。", "",
        "## 2. 数值误差", "",
        "| 路径 | 历史 | cycles误差 % | active能量误差 % | Decode-local EDP误差 % |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['decode_path']} | {row['history_tokens']} | {row['error_percent']['cycles']:.6f} | "
            f"{row['error_percent']['active_energy_j']:.6f} | {row['error_percent']['decode_local_edp_j_s']:.6f} |"
        )
    lines += [
        "", f"最大绝对cycles误差为 **{summary['max_abs_cycle_error_percent']:.6f}%**；最大绝对active能量误差为 **{summary['max_abs_active_energy_error_percent']:.6f}%**；最大绝对Decode-local EDP误差为 **{summary['max_abs_decode_local_edp_error_percent']:.6f}%**。", "",
        "## 3. 排名保持", "",
        "| 历史 | 指标 | Spearman | 成对反转数 | Top1保持 | Top3保留率 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in rankings:
        lines.append(
            f"| {row['history_tokens']} | {row['metric']} | {row['spearman']:.3f} | "
            f"{row['pairwise_inversions']} | {row['top1_retained']} | {row['top3_retention']:.3f} |"
        )
    lines += [
        "", "该校验只支持当前单步Decode插值用于后续粗筛的可信度，不等于完整服务、NoC、DRAM或热闭环。若局部EDP出现排名反转，应在精细阶段保留对应候选，不能只按粗排名删除。", "",
        "## 4. 证据与复现", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_coarse_fine_rank.py`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_coarse_fine_rank",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_coarse_fine_rank.py",
        "```", "",
        "下一步可进入Top候选的NoC/DRAM精细接口核对与最小协同仿真；BookSim2、Ramulator2和风冷热仿真尚未在本轮运行。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
