"""P84: P8/SA2 P-only backend, joint feedback and air-thermal coverage."""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import build_qwen35_decode_graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal import _areas, _run_point
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import (
    _run_booksim,
    select_trace_prefix,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback import (
    GLOBAL_CYCLE_PS,
    MEMORY_CYCLE_PS,
    _jsonl,
    build_request_trace,
    run_ramulator,
    select_flows,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto import _canonical
from tvsim_core.energy.thermal import ThermalRCConfig

ROOT = Path(__file__).resolve().parents[3]
P49_ANCHOR = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/anchors/p_only_h1024.json"
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P82 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_uncore_reevaluation/qwen35_uncore_reevaluation_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/qwen35_p8_ponly_evaluation_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p84_Qwen35_P8Ponly完整精细与风冷评估_20261203.md"
WORK = OUTPUT.parent / "artifacts"
NAME = "p8_sa2_d4t8_p_only_fair"
D16 = "p4_sa1_d16t16_fixed_prefill"
P_CORES = 8
D_CORES = 4


def _schedule(
    collect_trace: bool = False,
    noc_delays: dict[tuple[int, int], int] | None = None,
    external_delays: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    graph = build_qwen35_decode_graph(batch=8, history_tokens=1024)
    event = schedule_global_gdn(
        graph,
        core_count=P_CORES,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
        sa_count=2,
        noc_completion_latency_by_core_op=noc_delays,
        external_completion_latency_by_op=external_delays,
        collect_trace=collect_trace,
    )
    return graph, event


def _export_flows(graph: list[dict[str, Any]], event: dict[str, Any]) -> list[dict[str, Any]]:
    mc = P_CORES + D_CORES + 1
    starts = [row for row in event["trace_events"] if row["event"] == "start"]
    finishes = {
        (row["core"], row["op_id"]): row
        for row in event["trace_events"]
        if row["event"] == "finish"
    }
    flows = []
    for start in starts:
        if not start["external_bytes"]:
            continue
        op = graph[start["op_id"]]
        core = start["core"]
        assert 0 <= core < P_CORES
        is_write = op.get("external_direction", "read") == "write"
        size = start["external_bytes"]
        flows.append({
            "flow_id": f"f{len(flows):08d}",
            "op_id": op["id"],
            "op_name": op["name"],
            "core": core,
            "flow_type": "dram_write" if is_write else "dram_read",
            "source": core if is_write else mc,
            "destination": mc if is_write else core,
            "bytes": size,
            "packet_count_256B": ceil(size / 256),
            "start_cycle": start["cycle"],
            "finish_cycle": finishes[(core, op["id"])]["cycle"],
            "leaf_occupancy_cycles": start["leaf_occupancy_cycles"],
            "service_cycles": start["service_cycles"],
        })
    assert sum(row["bytes"] for row in flows) == event["noc_leaf_bytes"]
    return flows


def _run_noc(flows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[tuple[int, int], int]]:
    topology = endpoint_mesh(P_CORES, D_CORES)
    network_path = WORK / "p8_ponly_anynet.net"
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    selected = select_trace_prefix(flows)
    rows = [
        (
            flow["start_cycle"], flow["source"], flow["destination"],
            flow["packet_count_256B"], flow["leaf_occupancy_cycles"], index,
        )
        for index, flow in enumerate(selected)
    ]
    sample_period = max(row[0] + row[4] for row in rows) + sum(row[3] for row in rows) + 1024
    booksim = _run_booksim(
        "p8_ponly_paced_prefix", rows, network_path, sample_period,
        completion=True, work=WORK,
    )
    completion_path = WORK / "p8_ponly_paced_prefix_completions.csv"
    completions = _completions(completion_path)
    delays: dict[tuple[int, int], int] = {}
    flow_results = []
    for index, flow in enumerate(selected):
        completion = completions[index]
        assert completion["accepted_packets"] == flow["packet_count_256B"]
        extra = max(0, completion["completion_cycle"] - flow["finish_cycle"])
        if extra:
            delays[(flow["core"], flow["op_id"])] = extra
        flow_results.append({
            "flow_id": flow["flow_id"],
            "core": flow["core"],
            "op_id": flow["op_id"],
            "baseline_finish_cycle": flow["finish_cycle"],
            "booksim_completion_cycle": completion["completion_cycle"],
            "extra_completion_delay_cycles": extra,
        })
    booksim.update({
        "network": topology,
        "network_file": str(network_path.relative_to(ROOT)),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "flow_results": flow_results,
    })
    return booksim, delays


def _run_dram(flows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[int, int]]:
    selected = select_flows(flows)
    requests = build_request_trace(selected)
    request_path = WORK / "p8_ponly_dram_requests.jsonl"
    _jsonl(request_path, requests)
    raw, run_stats = run_ramulator(requests)
    completion_rows = []
    for request in requests:
        completion_rows.append({
            "request_id": request["request_id"],
            "flow_id": request["flow_id"],
            "op_id": request["op_id"],
            **raw[request["request_id"]],
        })
    completion_path = WORK / "p8_ponly_dram_completions.jsonl"
    _jsonl(completion_path, completion_rows)
    delays: dict[int, int] = {}
    flow_results = []
    for flow in selected:
        rows = [row for row in completion_rows if row["flow_id"] == flow["flow_id"]]
        assert len(rows) == flow["bytes"] // 32
        completion_mem = max(row["observed_completion_memory_cycle"] for row in rows)
        completion_global = ceil(completion_mem * MEMORY_CYCLE_PS / GLOBAL_CYCLE_PS)
        extra = max(0, completion_global - flow["finish_cycle"])
        if extra:
            delays[flow["op_id"]] = extra
        read_latencies = [row["depart"] - row["arrive"] for row in rows if row["type_id"] == 0]
        flow_results.append({
            "flow_id": flow["flow_id"],
            "core": flow["core"],
            "op_id": flow["op_id"],
            "flow_type": flow["flow_type"],
            "requests": len(rows),
            "baseline_finish_cycle": flow["finish_cycle"],
            "ramulator_completion_global_cycle": completion_global,
            "extra_completion_delay_cycles": extra,
            "read_latency_memory_cycles_min": min(read_latencies) if read_latencies else None,
            "read_latency_memory_cycles_mean": (
                sum(read_latencies) / len(read_latencies) if read_latencies else None
            ),
            "read_latency_memory_cycles_max": max(read_latencies) if read_latencies else None,
        })
    document = {
        "source": "new real Ramulator2 run over five independent x16 LPDDR5-6400 channels",
        "request_count": len(requests),
        "request_file": str(request_path.relative_to(ROOT)),
        "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        "completion_file": str(completion_path.relative_to(ROOT)),
        "completion_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
        "queue_retries": run_stats["queue_retries"],
        "flows": flow_results,
    }
    return document, delays


def _thermal_rows(
    p63: dict[str, Any], p67: dict[str, Any], p82: dict[str, Any]
) -> tuple[list[dict[str, Any]], float]:
    outline = next(
        row["stack_outline_mm2"] for row in p82["area_scenarios"]
        if row["configuration"] == NAME and row["tier"] == "nominal"
    )
    thermal = ThermalRCConfig(stack_area_mm2=outline, coolant_temp_c=50.0)
    rows = []
    for mix in ("short", "mixed", "long"):
        scenario = next(item for item in p63["scenarios"] if item["lout_mix"] == mix)
        found = next(
            row for row in scenario["results"] if _canonical(row)[0] == NAME
        )
        areas = _areas(p63, NAME, 8, 2, 4, 8, outline_mm2=outline)
        d_banks = next(
            item["manifest"]["d_sram_banks_total"]
            for item in p67["top8"] if item["configuration"] == NAME
        )
        rows.append(_run_point(
            NAME, mix, found, areas, 8, d_banks, thermal,
            outline_mm2=outline, p_only=True,
        ))
    return rows, outline


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    anchor = json.loads(P49_ANCHOR.read_text(encoding="utf-8"))
    p63 = json.loads(P63.read_text(encoding="utf-8"))
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    p82 = json.loads(P82.read_text(encoding="utf-8"))
    graph, baseline = _schedule(collect_trace=True)
    for key, anchor_key in (
        ("makespan_cycles_per_gdn_layer", "cycles"),
        ("dram_total_bytes", "dram_total_bytes"),
        ("noc_leaf_bytes", "noc_leaf_bytes"),
    ):
        assert baseline[key] == anchor[anchor_key], (key, baseline[key], anchor[anchor_key])
    flows = _export_flows(graph, baseline)
    flow_path = WORK / "p8_ponly_noc_flows.jsonl"
    with flow_path.open("w", encoding="utf-8") as handle:
        for flow in flows:
            handle.write(json.dumps(flow, separators=(",", ":")) + "\n")
    booksim, noc_delays = _run_noc(flows)
    dram, dram_delays = _run_dram(flows)
    _, feedback = _schedule(noc_delays=noc_delays, external_delays=dram_delays)
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    thermal, outline = _thermal_rows(p63, p67, p82)
    p8 = next(row for row in p67["top8"] if row["configuration"] == NAME)
    d16 = next(row for row in p67["top8"] if row["configuration"] == D16)
    p8_mixed = p8["metrics_by_scenario"]["mixed"]
    d16_mixed = d16["metrics_by_scenario"]["mixed"]
    comparison = {
        "throughput_change_percent": 100 * (
            p8_mixed["aggregate_output_tokens_per_second"]
            / d16_mixed["aggregate_output_tokens_per_second"] - 1
        ),
        "area_change_percent": 100 * (
            p8_mixed["audited_pd_area_mm2"] / d16_mixed["audited_pd_area_mm2"] - 1
        ),
        "energy_per_token_change_percent": 100 * (
            p8_mixed["energy_per_output_token_j"]
            / d16_mixed["energy_per_output_token_j"] - 1
        ),
    }
    document = {
        "schema": "tvsim.qwen35_p8_ponly_evaluation.v1",
        "scope": {
            "candidate": NAME,
            "event": "P49 P-only B8/h1024 anchor with SA2 and candidate-specific P-node endpoints",
            "noc": "new 14-endpoint anynet and paced BookSim2 whole-flow prefix",
            "dram": "one whole read flow and one whole write flow with real 32-B Ramulator2 requests",
            "joint_feedback": "independent NoC and DRAM delays in one P-only scheduler run",
            "thermal": "three P-only service-power HotSpot points at the P82 nominal outline",
        },
        "input_sha256": {
            "P49_anchor": hashlib.sha256(P49_ANCHOR.read_bytes()).hexdigest(),
            "P63": hashlib.sha256(P63.read_bytes()).hexdigest(),
            "P67": hashlib.sha256(P67.read_bytes()).hexdigest(),
            "P82": hashlib.sha256(P82.read_bytes()).hexdigest(),
        },
        "configuration": NAME,
        "network": booksim["network"],
        "flow_file": str(flow_path.relative_to(ROOT)),
        "flow_sha256": hashlib.sha256(flow_path.read_bytes()).hexdigest(),
        "full_event_flow_count": len(flows),
        "full_event_noc_bytes": baseline["noc_leaf_bytes"],
        "baseline_cycles": baseline["makespan_cycles_per_gdn_layer"],
        "noc_delays": [
            {"core": core, "op_id": op_id, "delay_cycles": delay}
            for (core, op_id), delay in sorted(noc_delays.items())
        ],
        "booksim": booksim,
        "dram": dram,
        "joint_feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
        "joint_cycle_change": (
            feedback["makespan_cycles_per_gdn_layer"]
            - baseline["makespan_cycles_per_gdn_layer"]
        ),
        "joint_cycle_change_percent": 100 * (
            feedback["makespan_cycles_per_gdn_layer"]
            / baseline["makespan_cycles_per_gdn_layer"] - 1
        ),
        "joint_feedback_event": feedback,
        "stack_outline_mm2": outline,
        "thermal": thermal,
        "comparison_vs_d16": comparison,
        "limitations": [
            "Only an early whole-flow NoC prefix and one read plus one write DRAM flow are evaluated",
            "NoC and DRAM delays are independent one-pass sensitivities, not iterative co-simulation",
            "The P-only service ranking still uses P63/P67 integration rather than full multi-request trace replay",
            "HotSpot uses steady average power, the P82 nominal outline and proxy uncore placement; transient, temperature-dependent leakage and P&R remain open",
        ],
    }
    _write(OUTPUT, document)
    mixed = next(row for row in thermal if row["scenario"] == "mixed")
    lines = [
        "# P84 — Qwen3.5-9B P8/P-only完整精细与风冷评估", "",
        "日期：2026-12-03  ",
        "状态：P8/P-only专属14端点NoC、真实DRAM请求、联合事件回灌和三点风冷均完成。", "",
        f"- P49锚点保持一致：Decode **{baseline['makespan_cycles_per_gdn_layer']:,} cycles**；全事件导出**{len(flows)} flows**。",
        f"- BookSim2前缀：**{booksim['flow_count']} flows / {booksim['scheduled_packets']} packets**；packet/network延迟 **{booksim['packet_latency_average_cycles']:.3f}/{booksim['network_latency_average_cycles']:.3f} cycles**。",
        f"- Ramulator2：**{dram['request_count']} requests**，queue retry **{dram['queue_retries']}**。",
        f"- 联合反馈：**{baseline['makespan_cycles_per_gdn_layer']:,} → {feedback['makespan_cycles_per_gdn_layer']:,} cycles（{document['joint_cycle_change']:+d}）**。",
        f"- mixed风冷：**{mixed['average_power_w']:.6f} W / {mixed['max_temperature_c']:.2f}°C**，outline **{outline:.6f} mm²**，持续吞吐 **{mixed['sustained_output_tokens_per_second']:.6f} token/s**。", "",
        "P-only动态计算功耗全部归入P核，D核仅保留静态/物理存在项；未复用fixed-PD后端时序。", "",
        f"- 相对P4/D16：当前P67 mixed服务模型吞吐 **{comparison['throughput_change_percent']:+.3f}%**，P+D面积 **{comparison['area_change_percent']:+.3f}%**，能量/token **{comparison['energy_per_token_change_percent']:+.3f}%**。",
        "- P8/P-only仅作为当前P67服务模型的最高吞吐对照；该排名不外推为全trace闭环后的吞吐保证。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- NoC/DRAM工件：`model_validation/evidence/tvsim2_qwen35/qwen35_p8_ponly_evaluation/artifacts/`",
        f"- HotSpot工件：`model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/artifacts/{NAME}/`", "",
        "限制：仍是小前缀一次性联合敏感性，不是全trace迭代闭环、完整多请求重放或热/P&R签核。", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_p8_ponly_evaluation",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_p8_ponly_evaluation.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline_cycles": document["baseline_cycles"],
        "joint_cycle_change": document["joint_cycle_change"],
        "noc_flows": len(flows),
        "noc_prefix_packets": booksim["scheduled_packets"],
        "dram_requests": dram["request_count"],
        "mixed": mixed,
        "comparison_vs_d16": comparison,
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
