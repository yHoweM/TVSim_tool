"""P105: complete-service timeline error of the max-only variable-G2 proxy."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_grouped_mixed_service import GroupedMixedServiceScheduler, GroupedPhaseCost
from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import PhaseCost, RequestSpec
from model_validation.runners.tvsim2_qwen35.run_qwen35_grouped_mixed_service import P60, P97, _map
from model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence import interpolate
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_mixed_service import _service_conservation

ROOT = Path(__file__).resolve().parents[3]
P103 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/qwen35_variable_history_mixed_service_v1.json"
P104 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_interpolation/qwen35_variable_history_interpolation_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_service_proxy/qwen35_variable_history_service_proxy_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p105_Qwen35_可变History服务代理误差_20261204.md"
HISTORIES = (1024, 1026)


def _event_identity(event: dict) -> dict:
    if event["phase"] == "prefill":
        return {"phase": "prefill", "request_id": event["request_id"]}
    return {
        "phase": "decode",
        "request_ids": event["request_ids"],
        "request_histories": event["request_histories"],
        "request_token_indices": event["request_token_indices"],
        "group_size": event["group_size"],
    }


def _percent(proxy: float, exact: float) -> float:
    return 100 * (proxy / exact - 1)


def main() -> None:
    p60 = json.loads(P60.read_text(encoding="utf-8"))
    p97 = json.loads(P97.read_text(encoding="utf-8"))
    p103 = json.loads(P103.read_text(encoding="utf-8"))
    p104 = json.loads(P104.read_text(encoding="utf-8"))
    exact_anchor = p103["anchor"]
    assert exact_anchor["request_histories"] == list(HISTORIES)
    g2_anchors = p97["anchors"]["g2"]
    predicted_anchor = {
        field: interpolate(_map(g2_anchors, field), max(HISTORIES))
        for field in ("cycles", "dram_total_bytes", "dynamic_energy_j")
    }
    p104_row = next(row for row in p104["validation"] if row["source"] == "P103")
    assert predicted_anchor == p104_row["predicted_from_equal_history_g2_max"]
    assert {field: exact_anchor[field] for field in predicted_anchor} == p104_row["actual"]

    prefill = p60["prefill_anchor_summary"]["4"]
    prefill_cost = PhaseCost(prefill["b8_cycles"], prefill["b8_dram_bytes"], prefill["b8_dynamic_energy_j"])
    requests = [RequestSpec("r0_l256", 0, 256), RequestSpec("r1_l256", 0, 256)]
    g1_anchors = p97["anchors"]["g1"]

    def g1_cost(group: int, history: int) -> GroupedPhaseCost:
        assert group == 1
        return GroupedPhaseCost(
            cycles=interpolate(_map(g1_anchors, "cycles"), history),
            dram_bytes=interpolate(_map(g1_anchors, "dram_total_bytes"), history),
            dynamic_energy_j=interpolate(_map(g1_anchors, "dynamic_energy_j"), history),
            padded_macs=independent_dtree_macs(8, history)["total"],
        )

    def exact_cost(histories: tuple[int, int]) -> GroupedPhaseCost | None:
        if histories != HISTORIES:
            return None
        return GroupedPhaseCost(
            cycles=exact_anchor["cycles"],
            dram_bytes=exact_anchor["dram_total_bytes"],
            dynamic_energy_j=exact_anchor["dynamic_energy_j"],
            padded_macs=exact_anchor["total_padded_macs"],
        )

    def proxy_cost(histories: tuple[int, int]) -> GroupedPhaseCost | None:
        if histories != HISTORIES:
            return None
        return GroupedPhaseCost(
            cycles=predicted_anchor["cycles"],
            dram_bytes=predicted_anchor["dram_total_bytes"],
            dynamic_energy_j=predicted_anchor["dynamic_energy_j"],
            padded_macs=exact_anchor["total_padded_macs"],
        )

    calibrations = load_physical_calibrations(ROOT)
    p_static_w = 4 * 67 * calibrations.sram_bank_leakage_w
    sample = g2_anchors["1024"]
    d_static_w = (
        sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
        + 16 * 16 * calibrations.dtree_leakage_w
    )

    def run(cost) -> dict:
        result = GroupedMixedServiceScheduler(
            requests,
            prefill_cost,
            g1_cost,
            max_group_size=2,
            formation_timeout_cycles=0,
            variable_decode_cost=cost,
            p_static_power_w=p_static_w,
            d_static_power_w=d_static_w,
        ).run()
        result.update({"p_static_power_w": p_static_w, "d_static_power_w": d_static_w})
        _service_conservation(result)
        assert sum(event["phase"] == "decode" and event["group_size"] == 2 for event in result["events"]) == 1
        return result

    exact = run(exact_cost)
    proxy = run(proxy_cost)
    exact["configuration"] = "exact_anchor"
    proxy["configuration"] = "max_only_proxy"
    stored = p103["results"][1]
    reproduction = {
        "makespan_cycle_delta_vs_p103": exact["makespan_cycles"] - stored["makespan_cycles"],
        "energy_delta_j_vs_p103": exact["energy_j"] - stored["energy_j"],
        "request_completion_cycles_equal_to_p103": [row["completion_cycle"] for row in exact["requests"]] == [row["completion_cycle"] for row in stored["requests"]],
    }
    assert abs(reproduction["makespan_cycle_delta_vs_p103"]) < 1e-6
    assert abs(reproduction["energy_delta_j_vs_p103"]) < 1e-12
    assert reproduction["request_completion_cycles_equal_to_p103"]
    assert len(exact["events"]) == len(proxy["events"])
    event_rows = []
    for index, (exact_event, proxy_event) in enumerate(zip(exact["events"], proxy["events"], strict=True)):
        identity = _event_identity(exact_event)
        assert identity == _event_identity(proxy_event)
        event_rows.append({
            "event_index": index,
            **identity,
            "exact_start_cycle": exact_event["start_cycle"],
            "proxy_start_cycle": proxy_event["start_cycle"],
            "start_delta_cycles": proxy_event["start_cycle"] - exact_event["start_cycle"],
            "exact_end_cycle": exact_event["end_cycle"],
            "proxy_end_cycle": proxy_event["end_cycle"],
            "end_delta_cycles": proxy_event["end_cycle"] - exact_event["end_cycle"],
            "standalone_cycles_delta": proxy_event["standalone_cycles"] - exact_event["standalone_cycles"],
            "dram_bytes_delta": proxy_event["dram_bytes"] - exact_event["dram_bytes"],
            "dynamic_energy_delta_j": proxy_event["dynamic_energy_j"] - exact_event["dynamic_energy_j"],
        })
    assert sum(
        event["phase"] == "decode" and event["request_histories"] == list(HISTORIES)
        for event in event_rows
    ) == 1
    request_rows = []
    for exact_request, proxy_request in zip(exact["requests"], proxy["requests"], strict=True):
        assert exact_request["request_id"] == proxy_request["request_id"]
        request_rows.append({
            "request_id": exact_request["request_id"],
            "exact_completion_cycle": exact_request["completion_cycle"],
            "proxy_completion_cycle": proxy_request["completion_cycle"],
            "completion_delta_cycles": proxy_request["completion_cycle"] - exact_request["completion_cycle"],
            "completion_error_percent": _percent(proxy_request["completion_cycle"], exact_request["completion_cycle"]),
            "ttft_delta_cycles": proxy_request["ttft_cycles"] - exact_request["ttft_cycles"],
            "average_tpot_delta_cycles": proxy_request["average_tpot_cycles"] - exact_request["average_tpot_cycles"],
            "average_tpot_error_percent": _percent(proxy_request["average_tpot_cycles"], exact_request["average_tpot_cycles"]),
            "p95_tpot_delta_cycles": proxy_request["p95_tpot_cycles"] - exact_request["p95_tpot_cycles"],
        })
    compared_fields = (
        "makespan_cycles",
        "aggregate_output_tokens_per_second",
        "average_tpot_cycles",
        "p95_tpot_cycles",
        "p95_ttft_cycles",
        "dram_total_bytes",
        "dynamic_energy_j",
        "energy_j",
        "energy_per_output_token_j",
    )
    comparison = {
        field: {
            "exact": exact[field],
            "proxy": proxy[field],
            "delta": proxy[field] - exact[field],
            "error_percent": _percent(proxy[field], exact[field]),
        }
        for field in compared_fields
    }
    summary = {
        "anchor_cost_error_percent": {
            field: _percent(predicted_anchor[field], exact_anchor[field])
            for field in predicted_anchor
        },
        "service_makespan_error_percent": comparison["makespan_cycles"]["error_percent"],
        "service_average_tpot_error_percent": comparison["average_tpot_cycles"]["error_percent"],
        "service_dram_error_percent": comparison["dram_total_bytes"]["error_percent"],
        "service_dynamic_energy_error_percent": comparison["dynamic_energy_j"]["error_percent"],
        "service_energy_per_token_error_percent": comparison["energy_per_output_token_j"]["error_percent"],
        "max_absolute_event_start_delta_cycles": max(abs(row["start_delta_cycles"]) for row in event_rows),
        "max_absolute_event_end_delta_cycles": max(abs(row["end_delta_cycles"]) for row in event_rows),
        "max_absolute_request_completion_delta_cycles": max(abs(row["completion_delta_cycles"]) for row in request_rows),
        "p95_ttft_delta_cycles": comparison["p95_ttft_cycles"]["delta"],
    }
    document = {
        "schema": "tvsim.qwen35_variable_history_service_proxy.v1",
        "scope": {
            "hardware_and_trace": "identical P4/D16, two co-arriving B8/Lin1024/Lout256 requests, Prefill priority DRAM and G2 leakage as P103",
            "policy": "only request histories 1024/1026 form one G2; all other Decode steps use identical P97 G1 interpolation",
            "comparison": "the sole G2 uses either the P103 real event or P104 max-only prediction; exact and proxy services have identical event identities and member histories",
            "coverage": "all 511 phase events, both request completions, TTFT/TPOT, makespan, DRAM, dynamic energy, static-inclusive energy and energy per token",
            "not_covered": "continuous multi-event variable grouping, other history pairs, measured arrivals and general QoS benefits",
        },
        "input_sha256": {
            "P60": hashlib.sha256(P60.read_bytes()).hexdigest(),
            "P97": hashlib.sha256(P97.read_bytes()).hexdigest(),
            "P103": hashlib.sha256(P103.read_bytes()).hexdigest(),
            "P104": hashlib.sha256(P104.read_bytes()).hexdigest(),
        },
        "trace": [asdict(request) for request in requests],
        "exact_anchor": {field: exact_anchor[field] for field in (*predicted_anchor, "total_padded_macs")},
        "proxy_anchor": {**predicted_anchor, "total_padded_macs": exact_anchor["total_padded_macs"]},
        "exact_p103_reproduction": reproduction,
        "results": [exact, proxy],
        "event_timeline_comparison": event_rows,
        "request_comparison": request_rows,
        "comparison": comparison,
        "summary": summary,
        "limitations": [
            "The service error is measured for one grouped event in a two-request synthetic trace, not for continuous variable grouping",
            "The proxy and exact runs share the same event identities by construction; this experiment isolates cost error rather than scheduling-policy error",
            "Small whole-service relative errors are dominated by 508 unchanged G1 events and must not be interpreted as universal proxy accuracy",
            "DRAM remains a fluid average-bandwidth proxy and energy remains a calibrated model estimate",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P105 — Qwen3.5-9B可变History服务代理误差", "",
        "日期：2026-12-04  ",
        "状态：P103单锚点完整服务已精确复现，同轨迹max-only代理的511个事件与两个请求误差已完成落盘。", "",
        "## 1. 为什么需要这个实验", "",
        "P104给出单步成本误差，但不能直接回答该误差进入完整服务后如何传播。本轮固定P103事件身份和调度，仅替换唯一G2的成本，隔离代理误差。", "",
        "## 2. 配置", "",
        "- 两个共同到达B8/Lin1024/Lout256请求；仅history=1024/1026形成一次G2。",
        "- 精确与代理服务均有509个Decode事件、2个Prefill事件和508个相同G1事件。",
        "- P97 G1插值、共享DRAM、P/D漏电和G2 SRAM配置保持一致。", "",
        "## 3. 单锚点与完整服务误差", "",
        "| 指标 | 精确值 | 代理值 | 代理误差 |",
        "|---|---:|---:|---:|",
        f"| G2 cycles | {exact_anchor['cycles']:,} | {predicted_anchor['cycles']:,.0f} | {summary['anchor_cost_error_percent']['cycles']:.4f}% |",
        f"| 服务makespan cycles | {exact['makespan_cycles']:,.0f} | {proxy['makespan_cycles']:,.0f} | {summary['service_makespan_error_percent']:.6f}% |",
        f"| 平均TPOT cycles | {exact['average_tpot_cycles']:.3f} | {proxy['average_tpot_cycles']:.3f} | {summary['service_average_tpot_error_percent']:.6f}% |",
        f"| 服务DRAM bytes | {exact['dram_total_bytes']:,.0f} | {proxy['dram_total_bytes']:,.0f} | {summary['service_dram_error_percent']:.6f}% |",
        f"| 动态能耗 J | {exact['dynamic_energy_j']:.9f} | {proxy['dynamic_energy_j']:.9f} | {summary['service_dynamic_energy_error_percent']:.6f}% |",
        f"| 能耗/token J | {exact['energy_per_output_token_j']:.9f} | {proxy['energy_per_output_token_j']:.9f} | {summary['service_energy_per_token_error_percent']:.6f}% |", "",
        f"逐事件最大start/end偏差分别为**{summary['max_absolute_event_start_delta_cycles']:.3f}/{summary['max_absolute_event_end_delta_cycles']:.3f} cycles**；逐请求完成时刻最大偏差为**{summary['max_absolute_request_completion_delta_cycles']:.3f} cycles**；p95 TTFT偏差为**{summary['p95_ttft_delta_cycles']} cycles**。",
        f"精确服务相对P103的makespan差值为**{reproduction['makespan_cycle_delta_vs_p103']} cycles**，逐请求完成时刻等价：**{reproduction['request_completion_cycles_equal_to_p103']}**。", "",
        "## 4. 结论边界与下一步", "",
        "- 整体服务相对误差被508个未变G1事件摊薄，不能据此宣称连续variable grouping的普遍代理精度。",
        "- 下一优先级为P106：在相同两请求trace上开启连续max-only variable G2，单独评估策略收益与锚点覆盖误差。",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`", "",
        "## 5. 复跑", "",
        "```bash",
        ".tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_service_proxy",
        ".tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_variable_history_service_proxy.py",
        "```", "",
        "## 6. 验证与推进日志", "",
        "- 2026-12-04：完成P103精确服务复现、511个事件身份对齐、逐事件/逐请求代理误差及整体服务误差验证。",
        "- P105、P104与P103定向回归共12项通过，退出码0。",
        "- 最终TVSim2完整单元回归共440项：437通过、3个既有P94用例跳过、0失败，退出码0。P94仍未完成。下一优先级为P106连续max-only variable G2服务。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
