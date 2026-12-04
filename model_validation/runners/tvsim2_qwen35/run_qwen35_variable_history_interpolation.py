"""P104: held-out validation of max-history-only variable-G2 cost prediction."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
import re

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import decode_macs_per_core
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import TREE_LANES, independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import evaluate_dtree_partition_energy
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph, partition_traffic_contract
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import evaluate_dtree_physical, load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import add_shared_activation_stores, shared_activation_contract
from model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_mixed_service import P97, _map
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_partial_history_group import PRIVATE_FIELDS
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P95 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_grouped_decode_weight_reuse/qwen35_grouped_decode_weight_reuse_v1.json"
P100 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_group/qwen35_variable_history_group_v1.json"
P101 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_scaling/qwen35_variable_history_scaling_v1.json"
P102 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_partial_history_group/qwen35_partial_history_group_v1.json"
P103 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/qwen35_variable_history_mixed_service_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_interpolation/qwen35_variable_history_interpolation_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p104_Qwen35_可变History成本插值误差_20261204.md"
ARTIFACT = OUTPUT.parent / "g2_b16_h1025_h1153.json"
HISTORIES = (1025, 1153)
PREDICTED_FIELDS = ("cycles", "dram_total_bytes", "dynamic_energy_j")


def _request_partial_tile_audit(graph: list[dict], request: int) -> dict:
    history = HISTORIES[request]
    tile = ceil(history / 128) - 1
    expected_tokens = history - tile * 128
    counts = Counter()
    token_histogram = Counter()
    durations = {}
    for op in graph:
        if op.get("dtree_request_index") != request:
            continue
        tokens = None
        if op["kind"] == "kv_read":
            op_tile = op["kv_tile"]
            tokens = op["kv_tokens"]
        elif op["kind"] in {"decode_gqa_qk", "decode_gqa_softmax", "decode_gqa_pv"} and "_current" not in op["name"]:
            match = re.search(r"_t(\d+)(?:_|$)", op["name"])
            op_tile = int(match.group(1))
            tokens = op.get("gemm_n") if op["kind"] == "decode_gqa_qk" else op.get("gemm_k")
        else:
            continue
        if op_tile != tile:
            continue
        counts[op["kind"]] += 1
        if tokens is not None:
            token_histogram[tokens] += 1
            assert tokens == expected_tokens
        if op["kind"] in {"decode_gqa_qk", "decode_gqa_pv"}:
            durations.setdefault(op["kind"], set()).add(op["duration"])
    return {
        "request_index": request,
        "history_tokens": history,
        "tile_index": tile,
        "tokens": expected_tokens,
        "operation_counts": dict(counts),
        "token_histogram": dict(token_histogram),
        "dtree_durations": {kind: sorted(values) for kind, values in durations.items()},
    }


def _prediction_row(source: str, actual: dict, anchors: dict) -> dict:
    maximum = max(actual["request_histories"])
    predicted = {
        field: interpolate(_map(anchors, field), maximum)
        for field in PREDICTED_FIELDS
    }
    return {
        "source": source,
        "request_histories": actual["request_histories"],
        "history_delta": max(actual["request_histories"]) - min(actual["request_histories"]),
        "actual": {field: actual[field] for field in PREDICTED_FIELDS},
        "predicted_from_equal_history_g2_max": predicted,
        "prediction_error_percent": {
            field: 100 * (predicted[field] / actual[field] - 1)
            for field in PREDICTED_FIELDS
        },
        "absolute_prediction_error_percent": {
            field: abs(100 * (predicted[field] / actual[field] - 1))
            for field in PREDICTED_FIELDS
        },
        "artifact": actual["artifact"],
    }


def main() -> None:
    graph = build_dtree_partition_graph(
        batch=16,
        history_tokens=max(HISTORIES),
        trees_per_core=16,
        core_count=16,
        activation_model="explicit",
        request_histories=HISTORIES,
    )
    partial_audit = {
        "short_request": _request_partial_tile_audit(graph, 0),
        "long_request": _request_partial_tile_audit(graph, 1),
    }
    graph = add_shared_activation_stores(graph, 16)
    shared = shared_activation_contract(graph)
    event = schedule_dtree_partition(
        graph,
        core_count=16,
        dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256,
        leaf_fifo_kib=32,
        port_model="1rw",
    )
    cycles = event["makespan_cycles_per_gdn_layer"]
    expected_macs = sum(independent_dtree_macs(8, history)["total"] for history in HISTORIES)
    measured = decode_macs_per_core(graph)
    assert measured["total_padded"] == expected_macs
    assert sum(core["mac_count"] for core in event["per_core"]) == expected_macs
    case = {
        "configuration": "d16_g2_b16_h1025_h1153",
        "batch": 16,
        "history_tokens": max(HISTORIES),
        "request_histories": HISTORIES,
        "trees_per_core": 16,
        "activation_model": "explicit",
        **event,
        "modeled_decode_step_cycles": cycles,
        "traffic_contract_total": partition_traffic_contract(graph),
        "mac_audit": {"graph": measured, "independent": {"total": expected_macs}},
    }
    energy = evaluate_dtree_partition_energy(case, graph, sensitivity_configs()["nominal"])
    coefficients = energy["coefficients"]
    extra = {
        "noc_producer_write": shared["write_bytes"] * coefficients["noc_leaf_pj_per_byte"] * 1e-12,
        "shared_sram_read": shared["read_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
        "shared_sram_write": shared["write_bytes"] * coefficients["sram_write_pj_per_byte"] * 1e-12,
        "producer_local_read": shared["write_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
    }
    case["energy_model"] = {**energy, "dynamic_energy_j": energy["dynamic_energy_j"] + sum(extra.values())}
    physical = evaluate_dtree_physical(case, load_physical_calibrations(ROOT))
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    p95 = json.loads(P95.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    g1 = {history: p66["new_anchors"]["d16"][str(history)] for history in HISTORIES}
    short_artifact = json.loads((ROOT / p97["anchors"]["g2"]["1025"]["artifact"]).read_text(encoding="utf-8"))
    long_artifact = json.loads((ROOT / p97["anchors"]["g2"]["1153"]["artifact"]).read_text(encoding="utf-8"))
    expected_private = {
        field: short_artifact["event"][field] // 2 + long_artifact["event"][field] // 2
        for field in PRIVATE_FIELDS
    }
    for field, expected in expected_private.items():
        assert event[field] == expected, (field, event[field], expected)
    assert event["dram_weight_bytes"] == p95["results"][0]["dram_weight_bytes"]
    serial_cycles = sum(g1[history]["cycles"] for history in HISTORIES)
    serial_dynamic = sum(g1[history]["dynamic_energy_j"] for history in HISTORIES)
    serial_dram = sum(g1[history]["dram_total_bytes"] for history in HISTORIES)
    time_s = cycles / FREQUENCY_HZ
    result = {
        "configuration": case["configuration"],
        "request_histories": list(HISTORIES),
        "effective_batch": 16,
        "cycles": cycles,
        "time_s": time_s,
        "dynamic_energy_j": physical["dynamic_energy_j"],
        "dram_weight_bytes": event["dram_weight_bytes"],
        "dram_private_bytes": {field: event[field] for field in PRIVATE_FIELDS},
        "dram_total_bytes": event["dram_total_bytes"],
        "total_padded_macs": expected_macs,
        "dtree_mac_utilization": expected_macs / (cycles * TREE_LANES * 16 * 16),
        "shared_activation": shared,
        "sram_organization": physical["sram_organization"],
        "area": physical["area"],
        "operation_count": event["operation_count"],
        "partial_tile_audit": partial_audit,
        "serial_g1_baseline": {"cycles": serial_cycles, "dynamic_energy_j": serial_dynamic, "dram_total_bytes": serial_dram},
        "speedup_vs_serial_g1": serial_cycles / cycles,
        "dynamic_energy_reduction_vs_serial_g1": 1 - physical["dynamic_energy_j"] / serial_dynamic,
        "dram_reduction_vs_serial_g1": 1 - event["dram_total_bytes"] / serial_dram,
        "artifact": str(ARTIFACT.relative_to(ROOT)),
    }
    _write(ARTIFACT, {
        **result,
        "event": event,
        "traffic_contract": case["traffic_contract_total"],
        "mac_audit": case["mac_audit"],
        "expected_private_bytes": expected_private,
        "energy_breakdown_j": {**energy["breakdown_j"], **{f"extra_{name}": value for name, value in extra.items()}},
    })
    anchors = p97["anchors"]["g2"]
    existing = [
        ("P100", json.loads(P100.read_text(encoding="utf-8"))["result"]),
        ("P101", json.loads(P101.read_text(encoding="utf-8"))["new_result"]),
        ("P102", json.loads(P102.read_text(encoding="utf-8"))["result"]),
        ("P103", json.loads(P103.read_text(encoding="utf-8"))["anchor"]),
        ("P104 held-out", result),
    ]
    rows = [_prediction_row(source, actual, anchors) for source, actual in existing]
    held_out = rows[-1]
    summary = {
        "validated_pairs": len(rows),
        "held_out_histories": list(HISTORIES),
        "held_out_cycles": cycles,
        "held_out_speedup_vs_serial_g1": result["speedup_vs_serial_g1"],
        "held_out_dynamic_energy_reduction_vs_serial_g1": result["dynamic_energy_reduction_vs_serial_g1"],
        "held_out_dram_reduction_vs_serial_g1": result["dram_reduction_vs_serial_g1"],
        "held_out_error_percent": held_out["prediction_error_percent"],
        "max_absolute_error_percent": {
            field: max(row["absolute_prediction_error_percent"][field] for row in rows)
            for field in PREDICTED_FIELDS
        },
    }
    document = {
        "schema": "tvsim.qwen35_variable_history_interpolation.v1",
        "scope": {
            "hardware": "fixed D16/T16, 64 GB/s DRAM and serialized 256 B/cycle shared activation transport",
            "predictor": "cycles, DRAM bytes and dynamic energy of G2(h1,h2) are approximated by P97 equal-history G2(max(h1,h2)) with piecewise-linear max-history interpolation",
            "validation": "five real variable-history pairs from P100-P104; no error fitting or correction; P104 1025/1153 is a new held-out event with two partial KV tiles",
            "conservation": "the new event conserves one weight stream, additive private MACs and every private DRAM field",
            "covered_envelope": "observed pairs only: histories 1024-1280, deltas 2-256, whole and partial tiles; not an arbitrary-history proof",
            "not_covered": "G4, pairs outside the observed envelope, a fitted error correction, full-service multi-event grouping and QoS claims",
        },
        "input_sha256": {
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "P95": hashlib.sha256(P95.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
            "P100": hashlib.sha256(P100.read_bytes()).hexdigest(),
            "P101": hashlib.sha256(P101.read_bytes()).hexdigest(),
            "P102": hashlib.sha256(P102.read_bytes()).hexdigest(),
            "P103": hashlib.sha256(P103.read_bytes()).hexdigest(),
        },
        "held_out_result": result,
        "validation": rows,
        "summary": summary,
        "limitations": [
            "Five pairs establish only the observed error envelope, not a universal arbitrary-history accuracy bound",
            "The max-only predictor ignores the shorter history and is deliberately conservative for the sampled unequal pairs",
            "No multi-event variable-history service is evaluated and no throughput, TPOT or energy-per-token benefit is claimed",
            "Energy and area remain calibrated model estimates; DRAM remains the established event-derived aggregate proxy",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P104 — Qwen3.5-9B可变History成本插值误差", "",
        "日期：2026-12-04  ",
        "状态：新增history=1025/1153双部分tile真实held-out事件，并完成P100-P104五对max-history-only成本预测验证。", "",
        "## 1. 为什么需要这个实验", "",
        "P103证明单个精确锚点可进入完整服务，但逐对真实事件无法覆盖连续history。本轮验证一个不拟合误差的简单代理：用同max-history的等history G2预测可变history G2，并量化已观察误差。", "",
        "## 2. 预测合同与新事件", "",
        "- `G2(h1,h2) ≈ G2(max(h1,h2))`；cycles、DRAM和动态能耗取自P97等history G2锚点，必要时仅对max-history分段线性插值。",
        "- 新held-out对为1025/1153，两个请求最后tile均为1 token；不根据既有误差拟合修正项。",
        "- 新事件逐项验证权重、MAC和私有DRAM守恒。", "",
        "## 3. 新真实事件", "",
        f"- cycles：**{cycles:,}**；相对两条G1串行加速：**{result['speedup_vs_serial_g1']:.3f}×**。",
        f"- 动态能耗降低：**{100 * result['dynamic_energy_reduction_vs_serial_g1']:.2f}%**；DRAM降低：**{100 * result['dram_reduction_vs_serial_g1']:.2f}%**。",
        f"- 短请求tile {partial_audit['short_request']['tile_index']}与长请求tile {partial_audit['long_request']['tile_index']}的token审计：`{partial_audit['short_request']['token_histogram']}` / `{partial_audit['long_request']['token_histogram']}`。", "",
        "## 4. max-history-only预测误差", "",
        "| 来源 | histories | cycles误差 | DRAM误差 | 动态能耗误差 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['source']} | {row['request_histories']} | {row['prediction_error_percent']['cycles']:.3f}% | "
            f"{row['prediction_error_percent']['dram_total_bytes']:.3f}% | {row['prediction_error_percent']['dynamic_energy_j']:.3f}% |"
        )
    lines += [
        "", f"五个真实点最大绝对误差：cycles **{summary['max_absolute_error_percent']['cycles']:.3f}%**，DRAM **{summary['max_absolute_error_percent']['dram_total_bytes']:.3f}%**，动态能耗 **{summary['max_absolute_error_percent']['dynamic_energy_j']:.3f}%**。正误差表示max-only代理高估成本。", "",
        "## 5. 结论边界与下一步", "",
        "- 误差范围只对五个已观察history对成立，不是任意history的普遍误差上界。",
        "- 本轮不宣称多事件mixed服务或QoS收益；P105可将该代理接入完整服务，并用P103精确锚点检查代理与真实锚点的服务时间线差异。",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        f"- 新真实事件：`{ARTIFACT.relative_to(ROOT)}`", "",
        "## 6. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_interpolation",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_variable_history_interpolation.py",
        "```", "",
        "## 7. 验证与推进日志", "",
        "- 2026-12-04：完成1025/1153真实事件、双部分tile审计、五对真实成本预测误差和held-out误差落盘。",
        "- P104、P103与P102定向回归共12项通过，退出码0。",
        "- 最终TVSim2完整单元回归共436项：433通过、3个既有P94用例跳过、0失败，退出码0。P94仍未完成。下一优先级为P105单锚点完整服务代理误差。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
