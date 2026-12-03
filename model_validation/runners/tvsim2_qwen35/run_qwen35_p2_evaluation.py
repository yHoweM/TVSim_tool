"""P81: complete P2/SA1/D8/T16 backend and air-thermal coverage.

The D-side event trace is shared with P1/D8/T16. P2 only relabels endpoints and
uses a new 12-node anynet, so BookSim2 is rerun while the identical 192-request
Ramulator evidence is reused. Three new HotSpot points use P2 service energy
and the P2 area model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal import _areas, _run_point
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_flow_feedback import _completions
from model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke import _run_booksim, select_trace_prefix
from model_validation.runners.tvsim2_qwen35.run_qwen35_candidate_noc_compare import _graph
from model_validation.runners.tvsim2_qwen35.run_qwen35_noc_flow_contract import endpoint_mesh
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from model_validation.runners.tvsim2_qwen35.run_qwen35_topk_pareto import _canonical
from tvsim_core.energy.thermal import ThermalRCConfig

ROOT = Path(__file__).resolve().parents[3]
P63 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sa_count_dse/qwen35_sa_count_dse_v1.json"
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
P67 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_topk_pareto/qwen35_topk_pareto_v1.json"
P76 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_noc_compare/qwen35_candidate_noc_compare_v1.json"
P78 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_candidate_dram_compare/qwen35_candidate_dram_compare_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_p2_evaluation/qwen35_p2_evaluation_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p81_Qwen35_P2D8完整精细与风冷评估_20261202.md"
WORK = OUTPUT.parent / "artifacts"
NAME = "p2_sa1_d8t16_fixed_prefill"
BASE = "p1_sa1_d8t16_fixed_prefill"


def _relabel(flow: dict[str, Any]) -> dict[str, Any]:
    result = dict(flow)
    for key in ("source", "destination"):
        node = result[key]
        if 1 <= node <= 8:
            result[key] = node + 1
        elif node == 9:
            result[key] = 10
        elif node == 10:
            result[key] = 11
        else:
            raise ValueError(f"unexpected P1/D8 endpoint {node}")
    return result


def _thermal_rows(p63: dict[str, Any], p66: dict[str, Any], p67: dict[str, Any]) -> list[dict[str, Any]]:
    thermal = ThermalRCConfig(stack_area_mm2=80.0, coolant_temp_c=50.0)
    rows = []
    for mix in ("short", "mixed", "long"):
        found = None
        for document in (p63, p66):
            scenario = next(item for item in document["scenarios"] if item["lout_mix"] == mix)
            for row in scenario["results"]:
                name, _ = _canonical(row)
                if name == NAME:
                    found = row
        assert found is not None
        _, compact = _canonical(found)
        areas = _areas(p63, NAME, 2, 1, 8, 16)
        d_banks = next(item["manifest"]["d_sram_banks_total"] for item in p67["top8"] if item["configuration"] == NAME)
        rows.append(_run_point(NAME, mix, found, areas, 2, d_banks, thermal))
    return rows


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p63 = json.loads(P63.read_text(encoding="utf-8"))
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    p67 = json.loads(P67.read_text(encoding="utf-8"))
    p76 = json.loads(P76.read_text(encoding="utf-8"))
    p78 = json.loads(P78.read_text(encoding="utf-8"))
    base_noc = next(row for row in p76["results"] if row["configuration"] == BASE)
    base_dram = next(row for row in p78["results"] if row["configuration"] == BASE)
    flows = [_relabel(json.loads(line)) for line in (ROOT / base_noc["flow_file"]).read_text(encoding="utf-8").splitlines()]
    flow_path = WORK / "p2_noc_flows.jsonl"
    with flow_path.open("w", encoding="utf-8") as handle:
        for flow in flows:
            handle.write(json.dumps(flow, separators=(",", ":")) + "\n")
    assert all(0 <= flow["source"] < 12 and 0 <= flow["destination"] < 12 for flow in flows)
    topology = endpoint_mesh(2, 8)
    network_path = WORK / "p2_anynet.net"
    network_path.write_text(topology.pop("network_text"), encoding="utf-8")
    selected = select_trace_prefix(flows)
    rows = [(
        flow["start_cycle"], flow["source"], flow["destination"], flow["packet_count_256B"],
        flow["leaf_occupancy_cycles"], index,
    ) for index, flow in enumerate(selected)]
    sample_period = max(row[0] + row[4] for row in rows) + sum(row[3] for row in rows) + 1024
    booksim = _run_booksim("p2_paced_prefix", rows, network_path, sample_period, completion=True, work=WORK)
    completions = _completions(WORK / "p2_paced_prefix_completions.csv")
    delays: dict[int, int] = {}
    flow_results = []
    for index, flow in enumerate(selected):
        completion = completions[index]
        assert completion["accepted_packets"] == flow["packet_count_256B"]
        extra = max(0, completion["completion_cycle"] - flow["finish_cycle"])
        if extra:
            delays[flow["op_id"]] = extra
        flow_results.append({
            "flow_id": flow["flow_id"], "op_id": flow["op_id"],
            "baseline_finish_cycle": flow["finish_cycle"],
            "booksim_completion_cycle": completion["completion_cycle"],
            "extra_completion_delay_cycles": extra,
        })
    dram_delays = {int(op): delay for op, delay in base_dram["dram_delays_by_op"].items()}
    feedback = schedule_dtree_partition(
        _graph(8, 16), core_count=8, dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        noc_completion_latency_by_op=delays,
        external_completion_latency_by_op=dram_delays,
    )
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == base_dram["joint_feedback_event"][key]
    booksim["flow_results"] = flow_results
    thermal = _thermal_rows(p63, p66, p67)
    document = {
        "schema": "tvsim.qwen35_p2_evaluation.v1",
        "scope": {
            "candidate": NAME,
            "noc": "new 12-endpoint anynet and new paced BookSim2 run using the exact P1/D8 operation trace with P2 endpoint relabeling",
            "dram": "exact reuse of P78 P1/D8 real Ramulator completions; issue cycles and addresses are unchanged",
            "thermal": "three new P2 service-power HotSpot points",
        },
        "input_sha256": {
            "P63": hashlib.sha256(P63.read_bytes()).hexdigest(),
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "P67": hashlib.sha256(P67.read_bytes()).hexdigest(),
            "P76": hashlib.sha256(P76.read_bytes()).hexdigest(),
            "P78": hashlib.sha256(P78.read_bytes()).hexdigest(),
        },
        "configuration": NAME,
        "network": topology,
        "flow_file": str(flow_path.relative_to(ROOT)),
        "flow_sha256": hashlib.sha256(flow_path.read_bytes()).hexdigest(),
        "baseline_cycles": base_noc["baseline_cycles"],
        "noc_delays_by_op": delays,
        "dram_reused_from": BASE,
        "dram_requests": base_dram["request_count"],
        "dram_queue_retries": base_dram["queue_retries"],
        "joint_feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
        "joint_cycle_change": feedback["makespan_cycles_per_gdn_layer"] - base_noc["baseline_cycles"],
        "joint_cycle_change_percent": 100 * (feedback["makespan_cycles_per_gdn_layer"] / base_noc["baseline_cycles"] - 1),
        "booksim": booksim,
        "thermal": thermal,
        "joint_feedback_event": feedback,
        "limitations": [
            "Only the early NoC prefix is rerun; the full P2 trace is exported but not fully packet-simulated",
            "NoC and DRAM delays remain independent one-pass sensitivities, not iterative co-simulation",
            "P2 HotSpot uses the same steady-power and uncore attribution proxies as P77",
            "This closes P2 coverage but does not alter the balanced candidate automatically or establish a global optimum",
        ],
    }
    _write(OUTPUT, document)
    mixed = next(row for row in thermal if row["scenario"] == "mixed")
    lines = [
        "# P81 — Qwen3.5-9B P2/D8完整精细与风冷评估", "",
        "日期：2026-12-02  ", "状态：P2新12端点NoC、联合事件回灌和三点风冷均完成。", "",
        f"- 全事件flow已重标为P2端点并导出；BookSim2前缀为**{booksim['flow_count']} flows / {booksim['scheduled_packets']} packets**。",
        f"- packet/network延迟：**{booksim['packet_latency_average_cycles']:.3f}/{booksim['network_latency_average_cycles']:.3f} cycles**。",
        f"- 复用P1/D8的192个真实Ramulator完成，联合反馈：**{base_noc['baseline_cycles']:,} → {feedback['makespan_cycles_per_gdn_layer']:,} cycles（{document['joint_cycle_change']:+d}）**。",
        f"- mixed风冷：**{mixed['average_power_w']:.4f} W / {mixed['max_temperature_c']:.2f}°C**，持续吞吐{mixed['sustained_output_tokens_per_second']:.6f} token/s。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- P2流量、anynet和BookSim工件：`model_validation/evidence/tvsim2_qwen35/qwen35_p2_evaluation/artifacts/`",
        "- HotSpot工件：`model_validation/evidence/tvsim2_qwen35/qwen35_air_thermal/artifacts/p2_sa1_d8t16_fixed_prefill/`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_p2_evaluation",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_p2_evaluation.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cycles": document["joint_cycle_change"], "latency": booksim["packet_latency_average_cycles"], "mixed": mixed}, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
