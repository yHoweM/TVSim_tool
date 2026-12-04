"""P95: synchronized cross-request Decode grouping with one shared weight stream."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import (
    TREE_LANES,
    independent_dtree_macs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import evaluate_dtree_partition_energy
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    evaluate_dtree_physical,
    load_physical_calibrations,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import (
    add_shared_activation_stores,
    expected_shared_store_events,
    expected_shared_write_kib,
    shared_activation_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
BASELINE = P66.parent / "anchors/d16_h1024.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p95_Qwen35_跨请求Decode权重共享合批_20261204.md"
CASE_DIR = OUTPUT.parent / "cases"
REQUEST_BATCH = 8
GROUP_SIZES = (1, 2, 4)
D_CORES = 16
TREES_PER_CORE = 16
HISTORY_TOKENS = 1024


def _run_group(
    group_size: int,
    history_tokens: int = HISTORY_TOKENS,
    case_dir: Path = CASE_DIR,
) -> dict[str, Any]:
    batch = REQUEST_BATCH * group_size
    case_name = f"g{group_size}_b{batch}.json" if case_dir == CASE_DIR else f"g{group_size}_b{batch}_h{history_tokens}.json"
    graph = build_dtree_partition_graph(
        batch=batch,
        history_tokens=history_tokens,
        trees_per_core=TREES_PER_CORE,
        core_count=D_CORES,
        activation_model="explicit",
    )
    graph = add_shared_activation_stores(graph, batch)
    shared = shared_activation_contract(graph)
    assert shared["effective_batch"] == batch
    assert shared["write_bytes"] == expected_shared_write_kib(batch) * 1024
    assert shared["producer_store_events"] == expected_shared_store_events(batch)
    event = schedule_dtree_partition(
        graph,
        core_count=D_CORES,
        dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256,
        leaf_fifo_kib=32,
        port_model="1rw",
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    contract = partition_traffic_contract(graph)
    measured = decode_macs_per_core(graph)
    expected = independent_dtree_macs(batch, history_tokens)
    assert measured["total_padded"] == expected["total"]
    assert sum(core["mac_count"] for core in event["per_core"]) == expected["total"]
    case = {
        "configuration": f"d16_g{group_size}_b{batch}_h{history_tokens}",
        "batch": batch,
        "history_tokens": history_tokens,
        "trees_per_core": TREES_PER_CORE,
        "activation_model": "explicit",
        **event,
        "modeled_decode_step_cycles": cycles,
        "traffic_contract_total": contract,
        "mac_audit": {"graph": measured, "independent": expected},
    }
    nominal = sensitivity_configs()["nominal"]
    energy = evaluate_dtree_partition_energy(case, graph, nominal)
    coefficients = energy["coefficients"]
    extra = {
        "noc_producer_write": shared["write_bytes"] * coefficients["noc_leaf_pj_per_byte"] * 1e-12,
        "shared_sram_read": shared["read_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
        "shared_sram_write": shared["write_bytes"] * coefficients["sram_write_pj_per_byte"] * 1e-12,
        "producer_local_read": shared["write_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
    }
    case["energy_model"] = {
        **energy,
        "dynamic_energy_j": energy["dynamic_energy_j"] + sum(extra.values()),
    }
    physical = evaluate_dtree_physical(case, load_physical_calibrations(ROOT))
    time_s = cycles / FREQUENCY_HZ
    private_fields = (
        "dram_x_bytes", "dram_state_read_bytes", "dram_kv_read_bytes", "dram_write_bytes",
    )
    result = {
        "configuration": case["configuration"],
        "request_count_per_group": group_size,
        "batch_per_request": REQUEST_BATCH,
        "effective_batch": batch,
        "history_tokens": history_tokens,
        "d_cores": D_CORES,
        "trees_per_d_core": TREES_PER_CORE,
        "output_tokens_per_group_step": batch,
        "cycles": cycles,
        "time_s": time_s,
        "aggregate_output_tokens_per_second": batch / time_s,
        "dynamic_energy_j": physical["dynamic_energy_j"],
        "active_energy_j": physical["energy_j"],
        "dynamic_energy_per_output_token_j": physical["dynamic_energy_j"] / batch,
        "active_energy_per_output_token_j": physical["energy_j"] / batch,
        "dynamic_average_power_w": physical["dynamic_energy_j"] / time_s,
        "active_average_power_w": physical["average_modeled_power_w"],
        "dram_weight_bytes": event["dram_weight_bytes"],
        "dram_private_bytes": {
            name: event[name] for name in private_fields
        },
        "dram_total_bytes": event["dram_total_bytes"],
        "noc_leaf_bytes": event["noc_leaf_bytes"],
        "shared_activation": shared,
        "sram_organization": physical["sram_organization"],
        "area": physical["area"],
        "total_padded_macs": expected["total"],
        "dtree_mac_utilization": expected["total"] / (
            cycles * TREE_LANES * D_CORES * TREES_PER_CORE
        ),
        "dram_busy_cycles": event["dram_busy_cycles"],
        "dram_utilization": event["dram_utilization"],
        "activation_noc_utilization": event["activation_noc_utilization"],
        "operation_count": event["operation_count"],
        "energy_breakdown_j": {
            **energy["breakdown_j"],
            **{f"extra_{name}": value for name, value in extra.items()},
        },
        "artifact": str((case_dir / case_name).relative_to(ROOT)),
    }
    artifact = {
        **result,
        "event": event,
        "traffic_contract": contract,
        "mac_audit": case["mac_audit"],
        "shared_activation_extra_dynamic_energy_j": extra,
    }
    _write(case_dir / case_name, artifact)
    return result


def main() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    rows = [_run_group(group) for group in GROUP_SIZES]
    first = rows[0]
    assert first["cycles"] == baseline["cycles"]
    assert first["dynamic_energy_j"] == baseline["dynamic_energy_j"]
    assert first["active_energy_j"] == baseline["active_energy_j"]
    assert first["dram_total_bytes"] == baseline["dram_total_bytes"]
    assert first["noc_leaf_bytes"] == baseline["noc_leaf_bytes"]
    assert first["area"]["total_mm2"] == baseline["area"]["total_mm2"]
    for row in rows:
        group = row["request_count_per_group"]
        assert row["dram_weight_bytes"] == first["dram_weight_bytes"]
        assert row["total_padded_macs"] == group * first["total_padded_macs"]
        for name, value in row["dram_private_bytes"].items():
            assert value == group * first["dram_private_bytes"][name]
        row["serial_baseline"] = {
            "cycles": group * first["cycles"],
            "dynamic_energy_j": group * first["dynamic_energy_j"],
            "active_energy_j": group * first["active_energy_j"],
            "dram_total_bytes": group * first["dram_total_bytes"],
            "aggregate_output_tokens_per_second": first["aggregate_output_tokens_per_second"],
        }
        row["speedup_vs_serial_g1"] = row["serial_baseline"]["cycles"] / row["cycles"]
        row["throughput_gain_vs_g1"] = row["aggregate_output_tokens_per_second"] / first["aggregate_output_tokens_per_second"] - 1
        row["dram_bytes_per_output_token"] = row["dram_total_bytes"] / row["effective_batch"]
        row["dram_bytes_per_token_reduction_vs_g1"] = 1 - row["dram_bytes_per_output_token"] / (first["dram_total_bytes"] / REQUEST_BATCH)
        row["dynamic_energy_per_token_reduction_vs_g1"] = 1 - row["dynamic_energy_per_output_token_j"] / first["dynamic_energy_per_output_token_j"]
        row["active_energy_per_token_reduction_vs_g1"] = 1 - row["active_energy_per_output_token_j"] / first["active_energy_per_output_token_j"]
        row["additional_shared_sram_banks_vs_g1"] = row["shared_activation"]["bank_count"] - first["shared_activation"]["bank_count"]
        _write(CASE_DIR / f"g{group}_b{row['effective_batch']}.json", {
            **json.loads((CASE_DIR / f"g{group}_b{row['effective_batch']}.json").read_text(encoding="utf-8")),
            "serial_baseline": row["serial_baseline"],
            "speedup_vs_serial_g1": row["speedup_vs_serial_g1"],
            "throughput_gain_vs_g1": row["throughput_gain_vs_g1"],
            "dram_bytes_per_output_token": row["dram_bytes_per_output_token"],
            "dram_bytes_per_token_reduction_vs_g1": row["dram_bytes_per_token_reduction_vs_g1"],
            "dynamic_energy_per_token_reduction_vs_g1": row["dynamic_energy_per_token_reduction_vs_g1"],
            "active_energy_per_token_reduction_vs_g1": row["active_energy_per_token_reduction_vs_g1"],
            "additional_shared_sram_banks_vs_g1": row["additional_shared_sram_banks_vs_g1"],
        })
    document = {
        "schema": "tvsim.qwen35_grouped_decode_weight_reuse.v1",
        "scope": {
            "hardware": "fixed P4/D16 candidate D side; sixteen 64-lane 7-cycle II=1 trees per D core; 64 GB/s DRAM and 256 B/cycle shared activation transport",
            "grouping": "G independent B8 requests at the same history and synchronized token boundary form one effective B=8G operation-level D-tree graph",
            "weight_reuse": "one global weight stream per linear tile serves all 8G sequences; weights are not retained across layers or token steps",
            "private_state": "GDN state, GQA KV, activations, MACs and generated tokens scale with G and remain request-private",
            "buffer_cost": "the shared activation address map and 64-KiB bank count scale with effective batch; the exposed serialized 256 B/cycle transport does not increase",
            "coverage": "one real operation-level grouped Decode step at history=1024; G=1 exactly reproduces the D16 P66 anchor",
            "not_covered": "asynchronous arrivals, group-formation wait, dynamic join/leave, full Lout, P/D service replay, QoS, transient power or silicon measurement",
        },
        "input_sha256": {
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "D16_h1024": hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
        },
        "results": rows,
        "summary": {
            "group_sizes": list(GROUP_SIZES),
            "g1_reproduces_p66": True,
            "max_speedup_vs_serial_g1": max(row["speedup_vs_serial_g1"] for row in rows),
            "max_throughput_gain_vs_g1": max(row["throughput_gain_vs_g1"] for row in rows),
            "max_dram_bytes_per_token_reduction": max(row["dram_bytes_per_token_reduction_vs_g1"] for row in rows),
            "max_dynamic_energy_per_token_reduction": max(row["dynamic_energy_per_token_reduction_vs_g1"] for row in rows),
            "max_dtree_mac_utilization": max(row["dtree_mac_utilization"] for row in rows),
            "max_shared_activation_banks": max(row["shared_activation"]["bank_count"] for row in rows),
        },
        "limitations": [
            "Synchronized equal-history groups isolate the hardware mechanism; they do not prove feasible grouping under the mixed arrival trace",
            "No group-formation delay, per-request completion reordering, TTFT or TPOT result is reported",
            "Shared SRAM capacity and leakage scale with effective batch, but the address map and serialized transport remain operation-level proxies",
            "Power is action-energy divided by grouped-step time with existing coefficients, not measured or phase-calibrated silicon power",
            "No candidate ranking, full-service throughput, thermal or final-chip conclusion is updated",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P95 — Qwen3.5-9B跨请求Decode权重共享合批", "",
        "日期：2026-12-04  ",
        "状态：固定D16硬件，G=1/2/4同步同history组的真实操作级Decode事件已完成；G=1精确复现P66。", "",
        "## 1. 为什么需要这个实验", "",
        "当前固定PD服务中D阶段占绝对主导，但增加D核只降低MAC利用率。本轮不增加硬件算力，检验多个独立B8请求能否通过共享同一权重流提高有效吞吐和能效。", "",
        "## 2. 配置与守恒合同", "",
        "- G=1/2/4分别对应1/2/4个独立B8请求，有效batch为B8/B16/B32；每个group step生成8/16/32个token。",
        "- 所有线性tile只读取一次全局权重；MAC、激活、GDN state、GQA KV和写回随G增长，不合并私有状态。",
        "- B16/B32共享激活地址图和64-KiB bank数显式扩容；全局共享传输仍限制为256 B/cycle。",
        "- 仅覆盖history=1024、同步token边界的单步Decode；没有异步组批等待、完整Lout或QoS结论。", "",
        "## 3. 结果", "",
        "| G | 有效batch | cycles | 相对串行加速 | token/s | DRAM B/token | 动态能耗/token降低 | D-tree MAC利用率 | 共享SRAM banks |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['request_count_per_group']} | {row['effective_batch']} | {row['cycles']:,} | "
            f"{row['speedup_vs_serial_g1']:.3f}× | {row['aggregate_output_tokens_per_second']:.3f} | "
            f"{row['dram_bytes_per_output_token']:.1f} | {100 * row['dynamic_energy_per_token_reduction_vs_g1']:.2f}% | "
            f"{100 * row['dtree_mac_utilization']:.2f}% | {row['shared_activation']['bank_count']} |"
        )
    lines += [
        "", "权重字节在所有G下保持不变；私有DRAM流量和MAC按G增长。上述token/s是同步group-step吞吐，不是mixed服务吞吐。",
        f"G4动态能耗/token降低{100 * rows[-1]['dynamic_energy_per_token_reduction_vs_g1']:.2f}%，但动态平均功率由{first['dynamic_average_power_w']:.3f}升至{rows[-1]['dynamic_average_power_w']:.3f} W；D侧active平均功率由{first['active_average_power_w']:.3f}升至{rows[-1]['active_average_power_w']:.3f} W。能效改善不等于瞬时功率下降。",
        f"G4的D侧审计面积由{first['area']['total_mm2']:.3f}增至{rows[-1]['area']['total_mm2']:.3f} mm²（+{100 * (rows[-1]['area']['total_mm2'] / first['area']['total_mm2'] - 1):.2f}%），总bank由{first['sram_organization']['total_banks']}增至{rows[-1]['sram_organization']['total_banks']}；这些是D侧单步功率/面积，不是全服务3 W平均功耗或完整芯片面积。", "",
        "## 4. 结论边界", "",
        "- 结果只证明同步同history条件下的权重共享机制及其buffer代价，不证明异步mixed trace可获得相同收益。",
        "- 功耗仍由现有动作能量系数推导，不是实测；本轮不更新候选排名或热结论。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 完整逐组事件：`model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/cases/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_decode_weight_reuse",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_grouped_decode_weight_reuse.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2), flush=True)
    for row in rows:
        print(row["configuration"], row["cycles"], row["speedup_vs_serial_g1"], row["aggregate_output_tokens_per_second"], row["dtree_mac_utilization"], flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
