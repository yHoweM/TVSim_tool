"""P67: unified Top-8 Pareto screening over the P63 and P66 service grids.

P64/P65 are mechanism/capacity studies without comparable multi-request service
rows, so they inform feasibility but do not invent new service candidates.
Selection uses hard QoS/content-area gates, per-scenario Pareto membership and
objective winners. Mean per-objective ranks are used only for deterministic
balanced/fill ordering, not as a claim of global optimality.
"""
from __future__ import annotations

import csv
import hashlib
import json
from math import isclose
from pathlib import Path
import re
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import dtree_sram_organization
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _is_dominated, _write

ROOT = Path(__file__).resolve().parents[3]
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
CSV_OUTPUT = OUTPUT.parent / "top8_metrics.csv"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p67_Qwen35_统一Top8_Pareto粗筛_20261202.md"
METRICS = (
    "audited_pd_area_mm2",
    "energy_per_output_token_j",
    "edp_j_s",
    "p95_tpot_cycles",
    "aggregate_output_tokens_per_second",
)
MAXIMIZE = {"aggregate_output_tokens_per_second"}
STACK_MIN_MM2 = 80.0
STACK_MAX_MM2 = 160.0
TOP_K = 8


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    p = row["p_cores"]
    sa = row.get("sa_count", row.get("sa_per_p_core"))
    if "d_cores" in row:
        d = row["d_cores"]
        trees = row["trees_per_d_core"]
    else:
        match = re.fullmatch(r"d(\d+)t(\d+)", row["d_hardware"])
        assert match
        d, trees = map(int, match.groups())
    policy = "p_only_fair" if row["policy"] == "p_only" else "fixed_prefill"
    name = f"p{p}_sa{sa}_d{d}t{trees}_{policy}"
    compact = {
        "configuration": name,
        "p_cores": p,
        "sa_per_p_core": sa,
        "d_cores": d,
        "trees_per_d_core": trees,
        "total_cores": p + d,
        "policy": policy,
        "p_area_mm2": row["p_area_mm2"],
        "d_area_mm2": row["d_area_mm2"],
        "qos_feasible": row["qos"]["feasible"],
        **{key: row[key] for key in METRICS},
    }
    return name, compact


def _scenario_pool(p63: dict[str, Any], p66: dict[str, Any], mix: str) -> dict[str, Any]:
    merged: dict[str, dict[str, Any]] = {}
    sources: dict[str, set[str]] = {}
    raw_rows = 0
    duplicate_rows = 0
    for source_name, document in (("P63", p63), ("P66", p66)):
        scenario = next(item for item in document["scenarios"] if item["lout_mix"] == mix)
        for row in scenario["results"]:
            raw_rows += 1
            name, compact = _canonical(row)
            if name in merged:
                duplicate_rows += 1
                for key in METRICS:
                    assert isclose(
                        merged[name][key], compact[key], rel_tol=1e-9, abs_tol=1e-12
                    ), (mix, name, key, merged[name][key], compact[key])
                assert merged[name]["qos_feasible"] == compact["qos_feasible"]
            else:
                merged[name] = compact
            sources.setdefault(name, set()).add(source_name)
    for name, row in merged.items():
        row["sources"] = sorted(sources[name])
    return {
        "lout_mix": mix,
        "raw_rows": raw_rows,
        "duplicate_rows": duplicate_rows,
        "rows": merged,
    }


def _rankings(rows: dict[str, dict[str, Any]], names: set[str]) -> dict[str, dict[str, int]]:
    result = {name: {} for name in names}
    for metric in METRICS:
        ordered = sorted(
            names,
            key=lambda name: (rows[name][metric], name),
            reverse=metric in MAXIMIZE,
        )
        for rank, name in enumerate(ordered, 1):
            result[name][metric] = rank
    return result


def _role_map(scenario_roles: list[dict[str, set[str]]], balanced: str) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {}
    for scenario in scenario_roles:
        for role, names in scenario.items():
            for name in names:
                roles.setdefault(name, []).append(role)
    roles.setdefault(balanced, []).append("balanced_mean_rank")
    return roles


def main() -> None:
    p63 = _load(P63)
    p66 = _load(P66)
    pools = [_scenario_pool(p63, p66, mix) for mix in ("short", "mixed", "long")]
    assert len({tuple(pool["rows"]) for pool in pools}) == 1
    all_names = set(pools[0]["rows"])
    robust = {
        name for name in all_names
        if all(pool["rows"][name]["qos_feasible"] for pool in pools)
        and all(pool["rows"][name]["audited_pd_area_mm2"] <= STACK_MAX_MM2 for pool in pools)
    }

    scenario_documents = []
    scenario_roles: list[dict[str, set[str]]] = []
    rank_totals = {name: 0 for name in robust}
    rank_counts = {name: 0 for name in robust}
    pareto_counts = {name: 0 for name in robust}
    for pool in pools:
        rows = pool["rows"]
        names = sorted(robust)
        pareto = {
            name for name in names
            if not any(_is_dominated(rows[name], rows[other]) for other in names if other != name)
        }
        for name in pareto:
            pareto_counts[name] += 1
        ranks = _rankings(rows, robust)
        for name in robust:
            rank_totals[name] += sum(ranks[name].values())
            rank_counts[name] += len(METRICS)
        roles: dict[str, set[str]] = {}
        for metric in METRICS:
            best = (max if metric in MAXIMIZE else min)(rows[name][metric] for name in names)
            tied = {name for name in names if rows[name][metric] == best}
            # A tied objective winner does not deserve another slot if a tied
            # peer is strictly better on the remaining objectives.
            winners = {
                name for name in tied
                if not any(_is_dominated(rows[name], rows[other]) for other in tied if other != name)
            }
            roles[metric] = winners
        scenario_roles.append(roles)
        scenario_documents.append({
            "lout_mix": pool["lout_mix"],
            "raw_rows": pool["raw_rows"],
            "duplicate_rows": pool["duplicate_rows"],
            "unique_candidates": len(rows),
            "robust_candidates": len(robust),
            "pareto_configurations": sorted(pareto),
            "objective_winners": {metric: sorted(winners) for metric, winners in roles.items()},
            "ranks": {name: ranks[name] for name in names},
            "rows": [rows[name] for name in sorted(rows)],
        })

    mean_ranks = {name: rank_totals[name] / rank_counts[name] for name in robust}
    balanced = min(robust, key=lambda name: (mean_ranks[name], name))
    mandatory = set().union(*(set().union(*roles.values()) for roles in scenario_roles))
    mandatory.add(balanced)
    ordered = sorted(
        robust,
        key=lambda name: (
            name not in mandatory,
            -pareto_counts[name],
            mean_ranks[name],
            name,
        ),
    )
    selected = ordered[:TOP_K]
    control = ordered[TOP_K]
    roles = _role_map(scenario_roles, balanced)

    manifests = {}
    for name in ordered[:TOP_K + 1]:
        row = pools[0]["rows"][name]
        manifests[name] = {
            "p_cores": row["p_cores"],
            "sa_per_p_core": row["sa_per_p_core"],
            "sa_shape": [128, 128],
            "d_cores": row["d_cores"],
            "total_cores": row["total_cores"],
            "trees_per_d_core": row["trees_per_d_core"],
            "d_tree_lanes": 64,
            "d_tree_pipeline_cycles": 7,
            "d_tree_ii": 1,
            "p_sram_banks_per_core": 67,
            "p_sram_bank_kib": 64,
            "d_sram_banks_total": dtree_sram_organization(row["d_cores"], batch=8)["total_banks"],
            "frequency_hz": 500_000_000,
            "service_shared_dram_bytes_per_cycle": 128,
            "service_shared_dram_gbps": 64,
            "policy": row["policy"],
            "audited_pd_area_mm2": row["audited_pd_area_mm2"],
            "remaining_uncore_and_whitespace_budget_to_160_mm2": STACK_MAX_MM2 - row["audited_pd_area_mm2"],
            "full_logic_area_status": "not closed; P+D content proxy only",
        }

    selected_rows = []
    for name in selected:
        item = {
            "configuration": name,
            "selection_order": selected.index(name) + 1,
            "roles": sorted(set(roles.get(name, []))),
            "pareto_scenario_count": pareto_counts[name],
            "mean_objective_rank": mean_ranks[name],
            "manifest": manifests[name],
            "metrics_by_scenario": {
                pool["lout_mix"]: {
                    key: pool["rows"][name][key] for key in METRICS
                }
                for pool in pools
            },
        }
        selected_rows.append(item)

    document = {
        "schema": "tvsim.qwen35_topk_pareto.v1",
        "scope": {
            "candidate_sources": "P63 and P66 service grids only; P64/P65 do not have comparable service rows",
            "workload": "Qwen3.5-9B B8/Lin1024; short/mixed/long synthetic Lout traces",
            "matrix": "34 unique canonical candidates per scenario after exact deduplication; all 34 pass QoS and the P+D<=160 content gate",
            "area": "32 Gb/DRAM die; 80-160 mm2 stack-outline target; P+D>160 is rejected, lower area is not penalized; uncore remains unclosed",
            "selection": "three-scenario robust QoS/content gate, five-objective Pareto, all objective winners and balanced point, then Pareto frequency and mean per-objective rank to fill Top8",
            "control": "highest-ranked robust candidate outside Top8, retained for later coarse/fine ranking validation",
        },
        "input_sha256": {
            "P63": hashlib.sha256(P63.read_bytes()).hexdigest(),
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
        },
        "objectives": {
            "minimize": [key for key in METRICS if key not in MAXIMIZE],
            "maximize": sorted(MAXIMIZE),
        },
        "scenarios": scenario_documents,
        "selection": {
            "top_k": TOP_K,
            "balanced_configuration": balanced,
            "mandatory_role_winners": sorted(mandatory),
            "configurations": selected,
            "control_configuration": control,
            "roles": {name: sorted(set(value)) for name, value in roles.items()},
        },
        "top8": selected_rows,
        "control": {
            "configuration": control,
            "mean_objective_rank": mean_ranks[control],
            "pareto_scenario_count": pareto_counts[control],
            "manifest": manifests[control],
            "metrics_by_scenario": {
                pool["lout_mix"]: {key: pool["rows"][control][key] for key in METRICS}
                for pool in pools
            },
        },
        "limitations": [
            "Top8 covers only the explicit P63/P66 service grid, not an un-scanned global design space",
            "P65 capacity points and P64 mechanism points are not promoted to service candidates without full service replay",
            "Area feasibility is conditional because NoC, DMA, PHY, MC, clock and P&R are not closed",
            "Service results use synthetic traces, Decode interpolation and fluid shared DRAM; no BookSim2/Ramulator2 result is claimed here",
            "Mean objective rank is an ordering aid with equal objective treatment, not a physically weighted utility or silicon measurement",
        ],
    }
    _write(OUTPUT, document)

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        fields = ["selection_order", "configuration", "scenario", *METRICS]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in selected_rows:
            for scenario, metrics in item["metrics_by_scenario"].items():
                writer.writerow({
                    "selection_order": item["selection_order"],
                    "configuration": item["configuration"],
                    "scenario": scenario,
                    **metrics,
                })

    mixed = next(item for item in scenario_documents if item["lout_mix"] == "mixed")
    mixed_rows = {row["configuration"]: row for row in mixed["rows"]}
    lines = [
        "# P67 — Qwen3.5-9B统一Top8 Pareto粗筛", "",
        "日期：2026-12-02  ", "状态：完成P63/P66服务候选的统一去重、资源manifest、QoS/内容面积门控、三负载Pareto与Top8筛选。", "",
        "## 1. 筛选口径", "",
        "- P63/P66每场景36行原始记录，精确去重后为34个规范候选；P4/SA1/D8/T16两个重复来源在浮点容差内一致。并列目标赢家再经全目标支配过滤，避免同一硬件的P-only/固定PD重复占位。", 
        "- P64是权重bank机制实验，P65是容量/驻留实验；二者没有同口径多请求服务行，不伪造为新增服务候选。",
        "- 所有34个候选在short/mixed/long均满足既有QoS，且P+D内容面积均小于160 mm²。完整logic die尚未闭合，因此这只是内容面积门控。",
        "- 先保留五种目标的逐场景赢家和平均目标秩均衡点，再按三场景Pareto出现次数、平均目标秩确定其余名额。平均秩只用于确定顺序，不是物理效用函数。", "",
        "## 2. Top8结果", "",
        "| 顺序 | 配置 | 选择依据 | Pareto场景数 | mixed面积 mm² | mixed能量/token J | mixed EDP J·s | mixed吞吐 token/s |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in selected_rows:
        name = item["configuration"]
        row = mixed_rows[name]
        reason = ", ".join(item["roles"]) or "Pareto frequency + mean rank"
        lines.append(
            f"| {item['selection_order']} | `{name}` | {reason} | {item['pareto_scenario_count']} | "
            f"{row['audited_pd_area_mm2']:.6f} | {row['energy_per_output_token_j']:.9f} | "
            f"{row['edp_j_s']:.3f} | {row['aggregate_output_tokens_per_second']:.6f} |"
        )
    lines += [
        "", "五个必选角色为：最小面积、最低能量/token、最低EDP、最低p95 TPOT/最高吞吐，以及平均目标秩均衡点。D12和D16依靠三场景Pareto与综合排序进入Top8，而非预设16核结论。", "",
        f"均衡点为 `{balanced}`。Top8之外的精细排序对照点为 `{control}`；它不是‘较差设计’，而是用于检查粗细模型是否漏掉优秀候选。", "",
        "## 3. 面积与资源边界", "",
        "Top8及control均生成资源manifest，固定500 MHz、128 B/cycle共享DRAM、64-lane/7-cycle/II=1 D-tree和67个P-SRAM bank/core，并记录D核、树数、D-SRAM总bank及P+D面积。160 mm²减去P+D的面积仅是uncore＋白空间预算，不是完整芯片可行性证明。", "",
        "80 mm²是32 Gb/DRAM die在0.4 Gb/mm²下的stack outline下界，不要求logic填满；160 mm²是当前0.2 Gb/mm²下限对应的上界。旧82.232 mm²不参与筛选。", "",
        "## 4. 证据、测试与下一步", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 表格：`{CSV_OUTPUT.relative_to(ROOT)}`",
        f"- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_topk_pareto.py`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_topk_pareto.py",
        "```", "",
        "下一步是在Top8＋control上校验粗模型与精细事件的排序，而不是直接宣称Top1为最终芯片。BookSim2、Ramulator2和风冷热仿真仍未在本轮运行。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Top8: {selected}")
    print(f"Control: {control}")
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
