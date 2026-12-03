"""P73: inject explicit TVSim source/destination/time flows into BookSim2.

A four-packet directed trace checks the injection-cycle adapter. The real smoke
then uses a whole-flow prefix of P72, capped at 256 flows and 4096 one-flit
packets. It is an interface validation, not a full-trace performance result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write

ROOT = Path(__file__).resolve().parents[3]
P71 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_flow_contract/qwen35_noc_flow_contract_v1.json"
P72 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_noc_trace_export/qwen35_noc_trace_export_v1.json"
BOOKSIM = ROOT / "third_party/booksim2/src/booksim"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_booksim_trace_smoke/qwen35_booksim_trace_smoke_v1.json"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p73_Qwen35_BookSim真实Trace注入接口_20261202.md"
WORK = OUTPUT.parent / "artifacts"
MAX_FLOWS = 256
MAX_PACKETS = 4096


def _metric(output: str, name: str) -> float:
    overall = output.split("====== Overall Traffic Statistics ======", 1)[1]
    match = re.search(rf"^{re.escape(name)} = ([0-9.eE+-]+)", overall, re.MULTILINE)
    if not match:
        raise ValueError(f"missing BookSim2 metric {name}")
    return float(match.group(1))


def select_trace_prefix(flows: list[dict[str, Any]], max_flows: int = MAX_FLOWS,
                        max_packets: int = MAX_PACKETS) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    packets = 0
    for flow in flows:
        count = flow["packet_count_256B"]
        if len(selected) >= max_flows or packets + count > max_packets:
            break
        selected.append(flow)
        packets += count
    if not selected:
        raise ValueError("trace prefix is empty")
    return selected


def _run_booksim(label: str, rows: list[tuple[int, ...]],
                 network_path: Path, sample_period: int,
                 watch: bool = False, completion: bool = False,
                 work: Path = WORK) -> dict[str, Any]:
    trace_path = work / f"{label}.trace"
    config_path = work / f"{label}.cfg"
    log_path = work / f"{label}.log"
    trace_path.write_text("".join(
        " ".join(str(value) for value in row) + "\n" for row in rows
    ), encoding="utf-8")
    watch_config = ""
    watch_path = work / f"{label}.watch"
    if watch:
        watch_ids = work / f"{label}.watch_ids"
        watch_ids.write_text("".join(f"{index}\n" for index in range(sum(row[3] for row in rows))), encoding="utf-8")
        watch_config = f"watch_file = {watch_ids};\nwatch_out = {watch_path};\n"
    if completion:
        completion_path = work / f"{label}_completions.csv"
        watch_config += f"trace_completion_out = {completion_path};\n"
    config_path.write_text(f"""topology = anynet;
routing_function = min;
network_file = {network_path};
traffic = trace;
injection_process = trace;
trace_file = {trace_path};
injection_rate = 1.0;
use_read_write = 0;
packet_size = 1;
channel_width = 2048;
num_vcs = 4;
vc_buf_size = 8;
wait_for_tail_credit = 1;
vc_allocator = islip;
sw_allocator = islip;
alloc_iters = 1;
credit_delay = 2;
routing_delay = 0;
vc_alloc_delay = 1;
sw_alloc_delay = 1;
input_speedup = 2;
output_speedup = 1;
internal_speedup = 1.0;
sim_type = latency;
warmup_periods = 1;
sample_period = {sample_period};
max_samples = 1;
latency_thres = -1.0;
include_queuing = 1;
{watch_config}""", encoding="utf-8")
    command = [str(BOOKSIM), str(config_path)]
    completed = subprocess.run(
        command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=120,
    )
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode not in {0, 255} or "====== Overall Traffic Statistics ======" not in completed.stdout:
        raise RuntimeError(f"BookSim2 trace run {label} failed; see {log_path}")
    packet_count = sum(row[3] for row in rows)
    node_count = len(network_path.read_text(encoding="utf-8").splitlines())
    injected_rate = _metric(completed.stdout, "Injected packet rate average")
    accepted_rate = _metric(completed.stdout, "Accepted packet rate average")
    injected_count = round(injected_rate * sample_period * node_count)
    accepted_count = round(accepted_rate * sample_period * node_count)
    if injected_count != packet_count or accepted_count != packet_count:
        raise AssertionError(
            f"packet conservation failed for {label}: expected {packet_count}, "
            f"injected {injected_count}, accepted {accepted_count}"
        )
    result = {
        "label": label,
        "flow_count": len(rows),
        "scheduled_packets": packet_count,
        "injected_packets_derived": injected_count,
        "accepted_packets_derived": accepted_count,
        "count_derivation": "round(overall_packet_rate * sample_period * node_count)",
        "sample_period_cycles": sample_period,
        "last_scheduled_start_cycle": max(row[0] for row in rows),
        "packet_latency_average_cycles": _metric(completed.stdout, "Packet latency average"),
        "network_latency_average_cycles": _metric(completed.stdout, "Network latency average"),
        "injected_packet_rate_average": injected_rate,
        "accepted_packet_rate_average": accepted_rate,
        "hops_average": _metric(completed.stdout, "Hops average"),
        "return_code": completed.returncode,
        "trace_file": str(trace_path.relative_to(ROOT)),
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "config_file": str(config_path.relative_to(ROOT)),
        "log_file": str(log_path.relative_to(ROOT)),
    }
    if watch:
        events = []
        pattern = re.compile(r"^\d+ \| node(\d+) \| Enqueuing flit \d+ \(packet (\d+)\) at time (\d+)\.$")
        for line in watch_path.read_text(encoding="utf-8").splitlines():
            match = pattern.match(line)
            if match:
                events.append(tuple(map(int, match.groups())))
        result["injection_events_source_pid_cycle"] = events
        result["watch_file"] = str(watch_path.relative_to(ROOT))
    return result


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p71 = json.loads(P71.read_text(encoding="utf-8"))
    p72 = json.loads(P72.read_text(encoding="utf-8"))
    contract = next(row for row in p71["candidates"] if row["configuration"] == "p4_sa1_d12t16_fixed_prefill")
    network_path = ROOT / contract["network_file"]

    directed_rows = [(0, 17, 4, 2), (1, 4, 16, 1), (3, 17, 5, 1)]
    directed = _run_booksim("directed_4packet", directed_rows, network_path, 64, watch=True)
    expected_events = [(17, 0, 0), (4, 1, 1), (17, 2, 1), (17, 3, 3)]
    if directed["injection_events_source_pid_cycle"] != expected_events:
        raise AssertionError(f"directed injection mismatch: {directed['injection_events_source_pid_cycle']}")

    flow_path = ROOT / p72["flow_file"]
    flows = [json.loads(line) for line in flow_path.read_text(encoding="utf-8").splitlines()]
    selected = select_trace_prefix(flows)
    rows = [(row["start_cycle"], row["source"], row["destination"], row["packet_count_256B"]) for row in selected]
    sample_period = max(row[0] for row in rows) + sum(row[3] for row in rows) + 1024
    real = _run_booksim("d12_real_prefix", rows, network_path, sample_period)
    real.update({
        "selection": "whole-flow P72 prefix, at most 256 flows and 4096 packets; no partial flow",
        "first_flow_id": selected[0]["flow_id"],
        "last_flow_id": selected[-1]["flow_id"],
        "selected_bytes": sum(row["bytes"] for row in selected),
        "flow_types": sorted({row["flow_type"] for row in selected}),
    })

    document = {
        "schema": "tvsim.qwen35_booksim_trace_smoke.v1",
        "scope": {
            "candidate": "P4/SA1/D12/T16 with P71 shared-activation and DRAM-MC endpoints",
            "adapter": "BookSim2 traffic=trace and injection_process=trace; per-source qtime calls provide the local cycle counter",
            "packetization": "one 256-byte flit per packet; at most one injected packet per source per cycle",
            "real_run": "small whole-flow prefix of the real P72 trace, not the full 36,694,272-packet trace",
            "status": "explicit source/destination/start-cycle BookSim2 interface smoke; no cross-candidate ranking",
        },
        "input_sha256": {
            "P71": hashlib.sha256(P71.read_bytes()).hexdigest(),
            "P72": hashlib.sha256(P72.read_bytes()).hexdigest(),
            "P72_flows": hashlib.sha256(flow_path.read_bytes()).hexdigest(),
            "P4D12_network": hashlib.sha256(network_path.read_bytes()).hexdigest(),
        },
        "directed_cycle_check": directed,
        "real_trace_prefix": real,
        "full_trace_context": {
            "flows": p72["flow_count"],
            "packets": p72["total_packets_256B"],
            "prefix_flow_fraction": len(selected) / p72["flow_count"],
            "prefix_packet_fraction": sum(row[3] for row in rows) / p72["total_packets_256B"],
        },
        "limitations": [
            "Only the reported whole-flow prefix was simulated; full-trace BookSim2 cost and latency remain open",
            "Per-flow packets are injected on consecutive source cycles; P72 leaf_occupancy_cycles is not yet used as a pacing envelope",
            "The per-source cycle counter follows TrafficManager qtime semantics; directed watch events verify this adapter but not beat-level TVSim coupling",
            "No BookSim2 latency is fed back into TVSim in this phase; no DRAM, energy, area, thermal or full-service conclusion is produced",
        ],
    }
    _write(OUTPUT, document)
    lines = [
        "# P73 — Qwen3.5-9B BookSim2真实Trace注入接口", "",
        "日期：2026-12-02  ", "状态：BookSim2已能直接消费带start/source/destination/packet_count的TVSim流量，并通过定向周期检查和真实trace前缀smoke。", "",
        "## 1. 适配器与定向校验", "",
        "- 新增`trace_schedule`、`TraceInjectionProcess`和`TraceTrafficPattern`；不修改BookSim2网络主循环。",
        "- 每个源按start排序，每周期最多注入一个packet；目的端队列与注入队列同步消费，reset可重放。",
        f"- 定向4包的`(source, pid, injection_cycle)`为`{expected_events}`，与预定0/1/1/3周期完全一致。",
        f"- 定向运行注入和接收均为**{directed['accepted_packets_derived']} packets**，平均packet延迟**{directed['packet_latency_average_cycles']:.6f} cycles**。", "",
        "## 2. P72真实流量前缀", "",
        f"- 选取完整流**{len(selected)}条**（{selected[0]['flow_id']}–{selected[-1]['flow_id']}），共**{real['scheduled_packets']:,} packets**、**{real['selected_bytes']:,} bytes**。",
        "- 上限为256 flows/4096 packets，且不截断单条flow；早期大state-load流使实际flow数小于256。",
        f"- BookSim2派生注入/接收计数均为**{real['accepted_packets_derived']:,}**，packet守恒通过。",
        f"- 平均packet延迟：**{real['packet_latency_average_cycles']:.6f} cycles**；平均network延迟：**{real['network_latency_average_cycles']:.6f} cycles**；平均hops：**{real['hops_average']:.6f}**。",
        f"- 该前缀只占完整P72 packets的**{100 * document['full_trace_context']['prefix_packet_fraction']:.6f}%**，不能外推为全trace或候选排名。", "",
        "## 3. 边界、证据与复现", "",
        "- 当前每个flow的packets在源端连续注入，尚未按P72 `leaf_occupancy_cycles`限速；本轮只证明显式源宿和开始周期接口。",
        "- 尚未将本轮延迟回灌TVSim，也未执行完整36,694,272-packet仿真、Ramulator联动、能耗或热评估。", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- 配置、trace、watch与原始日志：`model_validation/evidence/tvsim2_qwen35/qwen35_booksim_trace_smoke/artifacts/`",
        "- BookSim2适配器：`third_party/booksim2/src/trace_schedule.cpp`、`injection.cpp`、`traffic.cpp`", "",
        "```bash",
        "make -C third_party/booksim2/src -j4",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_booksim_trace_smoke",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_booksim_trace_smoke.py",
        "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"directed": directed, "real_trace_prefix": real}, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
