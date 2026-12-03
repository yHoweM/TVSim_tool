"""P69: minimal BookSim2-to-TVSim latency feedback and real Ramulator2 smoke.

BookSim2 uses a 4x4, 2048-bit/flit transpose network at the D12 event's mean
offered load. It is not a per-operation trace. Its rounded-up mean packet latency
is fed back as completion latency without extending link occupancy. Ramulator2
requests use real 32-byte LPDDR5 transactions and the existing TVSim event kernel.
"""
from __future__ import annotations

import hashlib
import json
from math import ceil
from pathlib import Path
import re
import subprocess
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import build_dtree_partition_graph
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import add_shared_activation_stores
from model_validation.runners.tvsim2_qwen35.run_qwen35_pcore_microbatch_dse import _write
from tvsim_core.engine.event import Accepted
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.memory.interface import MemoryRequest
from tvsim_core.memory.ramulator import RamulatorMemory, create_public_lpddr5_simulation

ROOT = Path(__file__).resolve().parents[3]
P66 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_dcore_extended_dse/qwen35_dcore_extended_dse_v1.json"
BOOKSIM = ROOT / "third_party/booksim2/src/booksim"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_fine_backend_smoke/qwen35_fine_backend_smoke_v1.json"
WORK = OUTPUT.parent / "artifacts"
REPORT = ROOT / "process/tvsim2_qwen35/notes/p69_Qwen35_BookSim_Ramulator最小闭环_20261202.md"
CORE_COUNT = 12
TOTAL_CORES = 16
NOC_BYTES_PER_CYCLE = 256
HISTORY = 1024

CONFIG = """topology = mesh;
k = 4;
n = 2;
routing_function = dor;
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
channel_width = 2048;
traffic = transpose;
packet_size = 1;
sim_type = latency;
warmup_periods = 2;
sample_period = 2000;
"""


def _metric(text: str, name: str) -> float:
    overall = text.split("====== Overall Traffic Statistics ======", 1)[1]
    match = re.search(rf"^{re.escape(name)} = ([0-9.eE+-]+)", overall, re.MULTILINE)
    if not match:
        raise ValueError(f"missing BookSim2 metric: {name}")
    return float(match.group(1))


def _run_booksim(rate: float, label: str) -> dict[str, Any]:
    config = WORK / f"booksim2_4x4_{label}.cfg"
    log = WORK / f"booksim2_4x4_{label}.log"
    config.write_text(CONFIG + f"injection_rate = {rate:.12f};\n", encoding="utf-8")
    command = [str(BOOKSIM), str(config)]
    completed = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_text(completed.stdout, encoding="utf-8")
    # This vendored BookSim2 build returns 255 after an otherwise successful run.
    if completed.returncode not in {0, 255} or "====== Overall Traffic Statistics ======" not in completed.stdout:
        raise RuntimeError(f"BookSim2 failed with return code {completed.returncode}; see {log}")
    return {
        "label": label,
        "requested_injection_packets_per_node_cycle": rate,
        "packet_latency_average_cycles": _metric(completed.stdout, "Packet latency average"),
        "accepted_packet_rate_average": _metric(completed.stdout, "Accepted packet rate average"),
        "hops_average": _metric(completed.stdout, "Hops average"),
        "return_code": completed.returncode,
        "config": str(config.relative_to(ROOT)),
        "log": str(log.relative_to(ROOT)),
        "command": command,
    }


def _d12_event(noc_latency: int) -> dict[str, Any]:
    checkpoint = WORK / f"d12_event_noc{noc_latency}.json"
    if checkpoint.is_file():
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    graph = build_dtree_partition_graph(
        batch=8,
        history_tokens=HISTORY,
        trees_per_core=16,
        core_count=CORE_COUNT,
        activation_model="explicit",
    )
    graph = add_shared_activation_stores(graph, 8)
    event = schedule_dtree_partition(
        graph,
        core_count=CORE_COUNT,
        dram_bytes_per_cycle=128,
        activation_bytes_per_cycle=256,
        leaf_fifo_kib=32,
        port_model="1rw",
        noc_completion_latency_cycles=noc_latency,
    )
    _write(checkpoint, event)
    return event


def _ramulator_smoke(request_count: int = 32) -> dict[str, Any]:
    simulation = create_public_lpddr5_simulation()
    try:
        transaction_bytes = simulation.transaction_bytes
        assert transaction_bytes == 32
        kernel = EventKernel(trace_enabled=False)
        backend = RamulatorMemory(
            "real_lpddr5", simulation, memory_cycle_ps=1250, technology="LPDDR5"
        )
        kernel.register(backend)
        tokens = []
        retries = 0
        for index in range(request_count):
            request = MemoryRequest(
                f"r{index}", index * transaction_bytes, transaction_bytes,
                is_write=(index % 4 == 3),
            )
            while True:
                result = backend.try_accept(request, kernel.now_ps, kernel)
                if isinstance(result, Accepted):
                    break
                retries += 1
                kernel.run(require_tokens=(result.wakeup_token,))
            tokens.append(request.token(backend.name))
        kernel.run(require_tokens=tuple(tokens))
        stats = backend.collect_command_stats()
        assert len(backend.completed) == request_count
        assert all(item.depart > item.arrive for item in backend.completed if item.type_id == 0)
        assert all(item.depart == -1 for item in backend.completed if item.type_id == 1)
        assert stats["num_read_reqs"] + stats["num_write_reqs"] == request_count
        assert stats["row_hits"] + stats["row_misses"] + stats["row_conflicts"] == request_count
        latencies = [item.depart - item.arrive for item in backend.completed if item.type_id == 0]
        return {
            "transaction_bytes": transaction_bytes,
            "requests": request_count,
            "reads": request_count - request_count // 4,
            "writes": request_count // 4,
            "queue_retries": retries,
            "completed_callbacks": len(backend.completed),
            "kernel_time_ps": kernel.now_ps,
            "latency_cycles_min": min(latencies),
            "latency_cycles_mean": sum(latencies) / len(latencies),
            "latency_cycles_max": max(latencies),
            "read_latency_scope": "type_id=0 reads only; write callbacks use Ramulator depart=-1",
            "command_stats": stats,
            "command_metrics": backend.command_metrics,
            "scope": "real LPDDR5 command timing through TVSim EventKernel; not yet fed into the D12 scheduler",
        }
    finally:
        simulation.finalize()


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    p66 = json.loads(P66.read_text(encoding="utf-8"))
    anchor_path = P66.parent / "anchors/d12_h1024.json"
    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    offered_rate = anchor["noc_leaf_bytes"] / (
        anchor["cycles"] * TOTAL_CORES * NOC_BYTES_PER_CYCLE
    )
    booksim = [
        _run_booksim(offered_rate, "1x"),
        _run_booksim(2 * offered_rate, "2x"),
    ]
    latency = ceil(booksim[0]["packet_latency_average_cycles"])
    baseline = _d12_event(0)
    feedback = _d12_event(latency)
    assert baseline["makespan_cycles_per_gdn_layer"] == anchor["cycles"]
    for key in ("dram_total_bytes", "noc_leaf_bytes", "operation_count"):
        assert feedback[key] == baseline[key]
    ramulator = _ramulator_smoke()

    document = {
        "schema": "tvsim.qwen35_fine_backend_smoke.v1",
        "scope": {
            "candidate": "P4/SA1/D12/T16; 16-endpoint 4x4 mesh sensitivity",
            "booksim": "stochastic transpose at event-derived mean offered rate; not a per-operation trace or final topology",
            "feedback": "ceil(BookSim2 mean packet latency) extends operation completion only; link/DRAM occupancy and bytes are unchanged",
            "ramulator": "32 real LPDDR5-6400 transactions through RamulatorMemory and TVSim EventKernel",
        },
        "input_sha256": {
            "P66": hashlib.sha256(P66.read_bytes()).hexdigest(),
            "D12_anchor": hashlib.sha256(anchor_path.read_bytes()).hexdigest(),
        },
        "booksim2": {
            "executable": str(BOOKSIM.relative_to(ROOT)),
            "channel_width_bits": 2048,
            "flit_bytes": NOC_BYTES_PER_CYCLE,
            "packet_flits": 1,
            "event_noc_bytes": anchor["noc_leaf_bytes"],
            "event_cycles": anchor["cycles"],
            "offered_packets_per_node_cycle": offered_rate,
            "results": booksim,
        },
        "tvsim_feedback": {
            "applied_completion_latency_cycles": latency,
            "baseline_cycles": baseline["makespan_cycles_per_gdn_layer"],
            "feedback_cycles": feedback["makespan_cycles_per_gdn_layer"],
            "cycle_change_percent": 100 * (
                feedback["makespan_cycles_per_gdn_layer"] / baseline["makespan_cycles_per_gdn_layer"] - 1
            ),
            "baseline_event": baseline,
            "feedback_event": feedback,
        },
        "ramulator2": ramulator,
        "limitations": [
            "BookSim2 transpose traffic is only an offered-load proxy; destination traces, multicast and actual P/D topology are not closed",
            "The 4x4 mesh is selected only because P4+D12 has 16 endpoints; it must not be reused as a cross-candidate ranking fabric or interpreted as freezing P4/D12",
            "One average NoC latency is applied uniformly to macro transfers; this is not per-packet backpressure or BookSim2 cycle coupling",
            "Ramulator2 completes real command-timed requests but its latency is not yet fed into the D12 operation scheduler",
            "No full-Lout, service, energy, area, thermal or global-optimum conclusion is produced",
        ],
    }
    _write(OUTPUT, document)

    feedback = document["tvsim_feedback"]
    lines = [
        "# P69 — Qwen3.5-9B BookSim2/Ramulator2最小闭环", "",
        "日期：2026-12-02  ", "状态：完成BookSim2→TVSim平均完成延迟回灌，以及真实Ramulator2→TVSim EventKernel多请求回调。两者尚未形成三工具联合逐事件闭环。", "",
        "## 1. BookSim2配置与负载", "",
        "- 选择Top8中的P4/SA1/D12/T16，仅因其16端点便于映射4×4 mesh做接口敏感性；这不冻结P4/D12，也不得把该4×4直接用于其他候选的跨配置排名。", 
        "- 每flit 2048 bit＝256 B，每packet一个flit，4 VC、DOR、transpose随机流量。",
        f"- D12 h=1024事件的NoC bytes和cycles给出平均每节点offered rate为 **{offered_rate:.9f} packet/cycle**。", "",
        "| 负载 | 平均packet延迟 cycles | accepted packet/node/cycle | 平均hops |",
        "|---|---:|---:|---:|",
    ]
    for row in booksim:
        lines.append(
            f"| {row['label']} | {row['packet_latency_average_cycles']:.6f} | "
            f"{row['accepted_packet_rate_average']:.9f} | {row['hops_average']:.6f} |"
        )
    lines += [
        "", "## 2. TVSim回灌", "",
        f"将1×负载平均packet延迟向上取整为 **{latency} cycles**，只延长外部/激活操作的完成时间，不延长链路或DRAM占用。D12基线为 **{feedback['baseline_cycles']:,} cycles**，回灌后为 **{feedback['feedback_cycles']:,} cycles**，变化 **{feedback['cycle_change_percent']:.6f}%**。操作数、DRAM bytes和NoC bytes均不变。", "",
        "这证明NoC延迟可以影响真实依赖图时序，但仍是统一平均延迟，不是逐packet BookSim2协同反压。", "",
        "## 3. Ramulator2真实请求", "",
        f"- 实际transaction粒度：**{ramulator['transaction_bytes']} B**；发送{ramulator['requests']}个读/写请求，其中读{ramulator['reads']}、写{ramulator['writes']}。",
        f"- 完成callback：**{ramulator['completed_callbacks']}**；队列重试：**{ramulator['queue_retries']}**；延迟范围：**{ramulator['latency_cycles_min']}–{ramulator['latency_cycles_max']} cycles**。",
        f"- DRAM请求与row hit/miss/conflict均完成守恒；kernel终点为{ramulator['kernel_time_ps']} ps。",
        "- 当前仅验证Ramulator→TVSim事件回调，尚未把该延迟回灌到D12调度。", "",
        "## 4. 证据与复现", "",
        f"- 证据：`{OUTPUT.relative_to(ROOT)}`",
        "- BookSim2配置和原始日志：`model_validation/evidence/tvsim2_qwen35/qwen35_fine_backend_smoke/artifacts/`",
        "- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_fine_backend_smoke.py`", "",
        "```bash",
        "python -m model_validation.runners.tvsim2_qwen35.run_qwen35_fine_backend_smoke",
        "python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_fine_backend_smoke.py",
        "```", "",
        "下一步是把TVSim的真实目的端/字节trace注入BookSim2，并把Ramulator完成延迟接入同一操作依赖图；在此之前不宣称完整三工具协同仿真。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "booksim": booksim,
        "tvsim_feedback": feedback,
        "ramulator2": ramulator,
    }, indent=2), flush=True)
    print(f"wrote {OUTPUT}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
