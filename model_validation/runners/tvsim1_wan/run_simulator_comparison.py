#!/usr/bin/env python3
"""Apples-to-apples TVSim vs SCALE-Sim v2.0.2 on one Wan2.1-1.3B DiT block.

Responds to Reviewer 1 Major Comment 2: end-to-end comparison against a
state-of-the-art accelerator simulator on the target workload, covering
(i) predicted makespan and traffic, (ii) simulation wall-clock time and
memory footprint, and (iii) event volume.

Scope contract
--------------
Both simulators execute exactly the same GEMM operator sequence of one
Wan2.1-1.3B transformer block (14 GEMM op sites; 58 SCALE-Sim layers after
per-head expansion of the batched attention GEMMs).  Vector/softmax
operators are excluded on both sides: SCALE-Sim models GEMMs only, so the
TVSim side runs a GEMM-only projection of the same block IR in which each
removed non-GEMM op is replaced by its transitive GEMM-ancestor edges
(ordering preserved).

TVSim leg: single core (ResourceGraph num_cores=1), 64x64 event-driven PE,
tile_events memory mode, dual off-chip memory (LPDDR5 51.2 GB/s (8ch x 6.4) activations +
HB-WMEM 100 GB/s static weights) from the modeled_asic_3d profile.

SCALE-Sim legs: 64x64 output-stationary array, per-operand SRAM buffers
sized so the three buffers total TVSim's 38 MiB global SRAM
(12970 KiB each), 1 GHz-equivalent cycle counting (word = 1 byte).
Two memory configurations:
  * ``calc``  — InterfaceBandwidth=CALC; SCALE-Sim's stall-free estimate
    mode, i.e. its best-case (compute-bound) prediction.
  * ``user``  — InterfaceBandwidth=USER with Bandwidth set to the effective
    external bandwidth of TVSim's dual-memory system at the same token
    count: eff_bw = total_offchip_bytes / max(t_lpddr5, t_hbw) where
    t_space = bytes_space / peak_bw_space.  This is the single-interface
    bandwidth that moves the same bytes in the same lower-bound time as the
    overlapped dual-memory system.

Usage
-----
  # single legs (each designed to run as its own subprocess so peak RSS is
  # attributable):
  python run_simulator_comparison.py tvsim_core --tokens 256 --output out.json
  python run_simulator_comparison.py scalesim --tokens 256 \
      --bw-mode calc --output out.json
  python run_simulator_comparison.py scalesim --tokens 256 \
      --bw-mode user --bandwidth 12 --output out.json

  # full study: probes (capped at MAX_COMPARISON_TOKENS) + summary
  python run_simulator_comparison.py run --probe-tokens 256 1024 \
      --budget-s 7200 --outdir model_validation/evidence/tvsim1_wan/simulator_comparison
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVIDENCE_DIR = ROOT / "model_validation" / "evidence" / "tvsim_core" / "simulator_comparison"

# DMA burst / residency transaction granularity.  4 KiB is the native
# tile-operand slice of a 64x64 INT8 tile (BF16 weight/output tiles are two
# transactions), so residency pool allocations match real region sizes and
# the event volume reflects actual tile-level work.  Larger aggregations were
# measured to deadlock the streaming residency pools (per-tile-slice region
# keys aligned up to the transaction size exhaust the 38 MiB global SRAM
# pool's aligned slots, and the 1 MiB cluster weight buffer holds too few
# aligned regions to feed the five concurrent first-wave projections).
SIMULATION_AGGREGATION_BYTES = 4096

# Flow-control queue sizing for the comparison legs.  SCALE-Sim's demand
# matrices have no queue backpressure at all, so the TVSim side runs with
# generously sized queues/credits: Retry backpressure then never engages, and
# timing is purely latency + bandwidth on both sides.  (With the default
# depths, 4 KiB transactions spin on ready wakeup tokens and inflate the
# event count ~100x without advancing simulation time.)
FLOW_CONTROL_OVERRIDES = {
    "pe_issue_queue_depth": 4096,
    "pe_completion_queue_depth": 4096,
    "vector_queue_depth": 4096,
    "noc_credits": 8192,
    "system_dma_max_outstanding": 4096,
    "system_dma_queue_depth": 16384,
    "dma_max_outstanding": 4096,
    "dma_queue_depth": 16384,
    "sram_bank_queue_depth": 4096,
    "local_sram_bank_queue_depth": 4096,
    "rf_max_outstanding": 4096,
}

# SCALE-Sim per-operand scratchpad sizing: ifmap+filter+ofmap buffers sum to
# TVSim's 38 MiB shared global SRAM (modeled_asic_3d).
SCALESIM_SRAM_TOTAL_KIB = 38 * 1024
SCALESIM_SRAM_KIB_PER_BUFFER = SCALESIM_SRAM_TOTAL_KIB // 3  # 12970 KiB

ARRAY_ROWS = 64
ARRAY_COLS = 64
ARRAY_MACS_PER_CYCLE = ARRAY_ROWS * ARRAY_COLS

WORKLOAD_PROFILE = "wan21_1_3b_480p"
HARDWARE_PROFILE = "modeled_asic_3d"

PROBE_TOKENS_DEFAULT = (256, 1024)
# Token counts above this are never simulated: the SCALE-Sim cost beyond the
# T=1024 probe is documented by extrapolation in the manuscript instead of
# being measured (revision decision: the comparison claims fidelity parity
# plus implementation cost at reachable scale, not a scaling sweep).
MAX_COMPARISON_TOKENS = 1024
FINAL_TOKEN_CANDIDATES: tuple[int, ...] = ()
# Never let one SCALE-Sim leg exceed this wall budget, and keep its predicted
# peak RSS (dominated by float64 demand/trace matrices, ~6 copies of the FFN
# demand matrix plus concat transients) inside this safety cap.
DEFAULT_BUDGET_S = 7200
SCALESIM_RSS_CAP_BYTES = 64 * 1024**3


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _peak_rss_kb() -> int:
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class _CountingTrace:
    """Trace sink that counts processed events without storing records.

    ``EventKernel`` appends one record per processed event when
    ``kernel.trace`` is not None; storing hundreds of millions of
    ``TraceRecord`` objects would dominate RSS, so this sink keeps only the
    count.  ``records`` stays empty so ``DiTDispatcher._append_trace`` is a
    no-op.
    """

    def __init__(self) -> None:
        self.count = 0
        self.records: tuple = ()

    def append(self, record: Any) -> None:
        del record
        self.count += 1


def _digest_payload(payload: Any) -> str:
    from hashlib import sha256

    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# ---------------------------------------------------------------------------
# Workload: GEMM-only projection of one Wan2.1-1.3B block
# ---------------------------------------------------------------------------


def build_gemm_only_block(tokens: int) -> tuple[Any, list[dict[str, Any]]]:
    """Build the Wan block IR at ``tokens`` visual tokens, GEMM ops only.

    Non-GEMM ops (norms, softmax, gating, residuals, GELU) are removed; each
    kept GEMM inherits the transitive GEMM-ancestor edges of removed ops so
    the original data-flow order is preserved.  Returns the filtered IR and
    the SCALE-Sim layer list (batched attention GEMMs expanded per head).
    """

    from tvsim_core.inputs import load_ai_workload_config
    from tvsim_core.ir_generator.ir import OpIR, WorkloadIR
    from tvsim_core.ir_generator.wan import build_wan_block

    workload = load_ai_workload_config(WORKLOAD_PROFILE)
    wan = replace(workload.to_wan_config(), visual_tokens=tokens)
    full = build_wan_block(wan, 0)

    direct_deps = {op.op_id: op.deps for op in full.ops}
    keep = {op.op_id for op in full.ops if op.kind == "gemm"}

    def kept_ancestors(op_id: str) -> tuple[str, ...]:
        found: list[str] = []
        stack = list(direct_deps[op_id])
        while stack:
            dep = stack.pop(0)
            if dep in keep:
                if dep not in found:
                    found.append(dep)
            else:
                stack.extend(d for d in direct_deps[dep] if d not in found)
        return tuple(found)

    ops = tuple(
        OpIR(
            op.op_id,
            op.kind,
            op.inputs,
            op.outputs,
            data_deps=kept_ancestors(op.op_id),
            attrs=dict(op.attrs),
        )
        for op in full.ops
        if op.op_id in keep
    )
    gemm_ir = WorkloadIR(
        full.schema_version, full.tensors, ops, metadata=dict(full.metadata)
    )

    layers: list[dict[str, Any]] = []
    for op in gemm_ir.ops:
        m = int(op.attrs["m"])
        n = int(op.attrs["n"])
        k = int(op.attrs["k"])
        batch = int(op.attrs.get("batch", 1))
        for head in range(batch):
            layers.append(
                {
                    "layer": op.op_id if batch == 1 else f"{op.op_id}.h{head}",
                    "op_id": op.op_id,
                    "m": m,
                    "n": n,
                    "k": k,
                    "macs": m * n * k,
                    "static_weight": bool(op.attrs.get("static_weight", False)),
                    "attention_role": op.attrs.get("attention_role"),
                }
            )
    return gemm_ir, layers


def _run_contract(tokens: int, layers: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "comparison": (
            "TVSim vs SCALE-Sim v2.0.2 on the identical GEMM operator sequence "
            "of one Wan2.1-1.3B transformer block"
        ),
        "workload_scope": {
            "visual_tokens": tokens,
            "gemm_op_sites": len({layer["op_id"] for layer in layers}),
            "scalesim_layers_after_head_expansion": len(layers),
            "total_macs": sum(layer["macs"] for layer in layers),
            "non_gemm_ops_excluded": [
                "layer_norm x3",
                "softmax x2",
                "vmul gate x2",
                "vadd residual x2",
                "gelu x1",
            ],
            "gemm_only_projection": (
                "removed non-GEMM ops are replaced by transitive GEMM-ancestor "
                "edges; per-head attention GEMMs are expanded into separate "
                "SCALE-Sim layers (SCALE-Sim v2 GEMM mode has no batch dim)"
            ),
        },
        "tvsim_core": {
            "version": "in-repo TVSim (JSA submission simulator)",
            "pe": "64x64 output-stationary event-driven PE, INT8, 1 GHz",
            "cores": 1,
            "memory_timing_mode": "tile_events",
            "attention_mode": "materialized (QK^T and PV as plain GEMMs)",
            "memory": (
                "dual off-chip: LPDDR5 51.2 GB/s (8ch x 6.4) (activations/outputs) + "
                "HB-WMEM 100 GB/s (static weights); 38 MiB global SRAM, "
                "128 KiB local SRAM; cluster weight buffer disabled (weights "
                "stage through global SRAM, matching SCALE-Sim's filter "
                "scratchpad role)"
            ),
            "transaction_aggregation_bytes": SIMULATION_AGGREGATION_BYTES,
            "precision_contract": (
                "INT8 GEMM/attention compute, BF16 weight storage and BF16 "
                "GEMM outputs (norm/residual dtype)"
            ),
        },
        "scalesim": {
            "version": "2.0.2",
            "array": "64x64 output-stationary, 1 word = 1 byte",
            "sram_per_operand_buffer_kib": SCALESIM_SRAM_KIB_PER_BUFFER,
            "sram_total_note": (
                "three dedicated per-operand buffers sum to 38 MiB, matching "
                "TVSim's shared global SRAM; TVSim's local SRAM and weight "
                "buffers are not credited to SCALE-Sim"
            ),
            "execution": "layers run sequentially (single array)",
            "bandwidth_modes": {
                "calc": "InterfaceBandwidth=CALC: stall-free estimate mode (best case)",
                "user": (
                    "InterfaceBandwidth=USER with Bandwidth = effective "
                    "external bandwidth of the TVSim dual-memory system at the "
                    "same token count"
                ),
            },
        },
        "alignment": [
            "same GEMM sequence, same operator order, same 64x64 OS array",
            "single TVSim core vs single SCALE-Sim array (both serialize GEMMs)",
            "matched total scratchpad SRAM (38 MiB)",
            "both count full tile/fold overheads (no sparsity, no skipping)",
        ],
        "known_divergences": [
            "SCALE-Sim word size is 1 byte for all operands; TVSim applies the "
            "paper precision contract (INT8 operands, BF16 outputs/weights), so "
            "byte-level traffic differs by dtype while element counts match",
            "SCALE-Sim always drains OFMAP to DRAM and re-reads operands per "
            "fold when they exceed its dedicated buffers; TVSim keeps "
            "intermediates in a shared 38 MiB SRAM pool with LRU residency",
            "TVSim's per-tile event pipeline overlaps memory of one operator "
            "with compute of another within a dependency wave; SCALE-Sim "
            "layers are strictly sequential",
            "SCALE-Sim CALC mode is stall-free (reported as its best case); "
            "the USER mode applies one shared interface bandwidth",
            "TVSim's cluster weight buffer (2x512 KiB) is disabled for this "
            "study: at tile-event granularity its 1 MiB pool holds too few "
            "aligned regions to feed the five concurrent first-wave "
            "projections (a TVSim scheduling limitation, not a SCALE-Sim "
            "advantage); weights instead stage through the shared 38 MiB "
            "global SRAM, the same role as SCALE-Sim's filter buffer",
        ],
        "event_volume_definitions": {
            "tvsim_core": (
                "events_processed = EventKernel.schedule() calls during the "
                "run (the kernel queue always drains to empty, so scheduled "
                "== processed); independently cross-checked on every leg by a "
                "counting trace sink on the processed-event path"
            ),
            "scalesim": (
                "trace_rows = total row count of the six per-layer trace "
                "matrices (IFMAP/FILTER/OFMAP x SRAM/DRAM) that SCALE-Sim "
                "writes as CSVs; SRAM traces carry one row per simulated "
                "cycle per buffer, DRAM traces one row per burst transaction"
            ),
        },
    }


# ---------------------------------------------------------------------------
# TVSim leg
# ---------------------------------------------------------------------------


def run_tvsim_leg(tokens: int) -> dict[str, Any]:
    """Execute the GEMM-only block on single-core TVSim (tile_events)."""

    from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
    from tvsim_core.dispatch.dispatcher import (
        DiTDispatcher,
        WanExecutionConfig,
        _RunAccumulator,
        _TraceMarker,
    )
    from tvsim_core.dispatch.scheduler import RoundRobinScheduler
    from tvsim_core.engine.kernel import EventKernel
    from tvsim_core.inputs import load_ai_workload_config, load_hardware_config
    from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
    from tvsim_core.memory.factory import create_memory_backends
    from tvsim_core.memory.router import MemoryRouter

    gemm_ir, layers = build_gemm_only_block(tokens)
    workload = load_ai_workload_config(WORKLOAD_PROFILE)
    hardware = load_hardware_config(HARDWARE_PROFILE)
    wan = workload.to_wan_config()
    execution = WanExecutionConfig.from_workload_and_hardware(
        workload, hardware=hardware
    )
    execution = replace(
        execution,
        attention_mode="materialized",
        memory_timing_mode="tile_events",
        coarse_gemm=False,
        coarse_vector=False,
        aggregate_folds=False,
        # See the SIMULATION_AGGREGATION_BYTES note: the 1 MiB cluster weight
        # buffer cannot hold enough aligned regions to feed the concurrent
        # first-wave projections, so weights stage through global SRAM.
        cluster_weight_buffer_capacity_bytes=0,
    )

    lowering = LoweringConfig(
        tile_m=execution.tile_m,
        tile_n=execution.tile_n,
        tile_k=execution.tile_k,
        vector_chunk=execution.vector_chunk,
        element_bytes=wan.element_bytes,
        gemm_element_bytes=execution.gemm_element_bytes,
        static_weight_element_bytes=execution.static_weight_element_bytes,
        attention_element_bytes=execution.attention_element_bytes,
        memory_timing_mode="tile_events",
        tile_buffer_slots=execution.tile_buffer_slots,
        attention_mode="materialized",
        shared_lpddr5_2d=execution.shared_lpddr5_2d,
        stage_through_sram=execution.stage_through_sram,
        sram_capacity_bytes=execution.sram_capacity_bytes,
        q_block_size=execution.tile_m,
        kv_block_size=execution.attention_kv_tile,
        local_sram_capacity_bytes=execution.local_sram_capacity_bytes,
        local_sram_banks=execution.local_sram_banks,
        local_sram_interleave_bytes=execution.local_sram_interleave_bytes,
        cluster_weight_buffer_capacity_bytes=(
            execution.cluster_weight_buffer_capacity_bytes
        ),
        cluster_weight_buffer_banks=execution.cluster_weight_buffer_banks,
        cluster_weight_buffer_interleave_bytes=(
            execution.cluster_weight_buffer_interleave_bytes
        ),
        hb_wmem_direct_to_local_sram=execution.hb_wmem_direct_to_local_sram,
    )
    router = MemoryRouter(
        create_memory_backends(
            lpddr5_backend=execution.lpddr5_backend,
            hb_wmem_backend=execution.hb_wmem_backend,
            fixed_latency_ps={
                "HB-WMEM": execution.hb_wmem_latency_ps,
                "LPDDR5": execution.memory_latency_ps,
            },
            bandwidth_bytes_per_ps={
                "HB-WMEM": execution.hb_wmem_bandwidth_bytes_per_ps,
                "LPDDR5": execution.lpddr5_bandwidth_bytes_per_ps,
            },
            max_outstanding=execution.max_outstanding,
            memory_cycle_ps=execution.cycle_ps,
            sram_capacity_bytes=execution.sram_capacity_bytes,
            sram_bandwidth_bytes_per_ps=execution.sram_bandwidth_bytes_per_ps,
            sram_read_latency_ps=execution.sram_read_latency_ps,
            sram_write_latency_ps=execution.sram_write_latency_ps,
            sram_max_outstanding=execution.sram_max_outstanding,
            lpddr5_capacity_bytes=execution.lpddr5_capacity_bytes,
            lpddr5_resident_bytes=execution.lpddr5_resident_bytes,
        )
    )
    resource_config = replace(
        ResourceGraphConfig.from_hardware_config(
            hardware,
            num_cores=1,
            dtype=execution.gemm_compute_dtype,
            dma_burst_bytes=SIMULATION_AGGREGATION_BYTES,
        ),
        retain_event_history=False,
        **FLOW_CONTROL_OVERRIDES,
    )
    graph = ResourceGraph(resource_config)
    dispatcher = DiTDispatcher(
        (gemm_ir,),
        lowering,
        execution.cycle_ps,
        router,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(1),
        trace_enabled=False,
    )
    kernel = EventKernel(trace_enabled=False)
    kernel.trace = _CountingTrace()
    router.register_backends(kernel)
    graph.register(kernel)
    if dispatcher._weight_buffer is not None:
        kernel.register(dispatcher._weight_buffer)
    marker = _TraceMarker()
    kernel.register(marker)

    lowered_start = perf_counter()
    lowered = lower_dit_block(gemm_ir, lowering, id_prefix="s0.b0.")
    lowering_wall_s = perf_counter() - lowered_start
    task_count = sum(
        int(op.metadata.get("task_count", len(op.tasks))) for op in lowered.operators
    )
    transfer_bytes = sum(t.size_bytes for op in lowered.operators for t in op.memory_transfers)

    accumulator = _RunAccumulator()
    wall_start = perf_counter()
    dispatcher._simulate_block_tile_events(
        lowered, 0, 0, accumulator, "s0.b0.", kernel, False, marker
    )
    wall_s = perf_counter() - wall_start
    peak_rss_kb = _peak_rss_kb()

    # kernel._sequence counts every EventKernel.schedule() call; the kernel
    # queue always drains to empty, so scheduled == processed events.
    events_processed = int(kernel._sequence)
    trace_records = kernel.trace.count

    by_space = {
        space: dict(sides)
        for space, sides in sorted(accumulator.memory_bytes_by_space.items())
    }
    lpddr5_bytes = sum(by_space.get("LPDDR5", {}).values())
    hb_wmem_bytes = sum(by_space.get("HB-WMEM", {}).values())
    total_offchip = lpddr5_bytes + hb_wmem_bytes
    lpddr5_bw_gbs = execution.lpddr5_bandwidth_bytes_per_ps * 1e3
    hbw_bw_gbs = execution.hb_wmem_bandwidth_bytes_per_ps * 1e3
    t_lpddr5_s = lpddr5_bytes / (lpddr5_bw_gbs * 1e9) if lpddr5_bytes else 0.0
    t_hbw_s = hb_wmem_bytes / (hbw_bw_gbs * 1e9) if hb_wmem_bytes else 0.0
    t_dual_min_s = max(t_lpddr5_s, t_hbw_s)
    effective_bw_gbs = (
        total_offchip / t_dual_min_s / 1e9 if t_dual_min_s > 0 else 0.0
    )

    return {
        "tokens": tokens,
        "simulator": "tvsim_core",
        "config": "tvsim_single_core_tile_events",
        "makespan_ps": int(accumulator.now_ps),
        "makespan_cycles": int(accumulator.now_ps // execution.cycle_ps),
        "cycle_ps": execution.cycle_ps,
        "clock_hz": 1e12 / execution.cycle_ps,
        "gemm_macs": int(accumulator.gemm_macs),
        "operator_count": len(gemm_ir.ops),
        "task_count": task_count,
        "logical_gemm_transfer_bytes": transfer_bytes,
        "traffic_bytes_by_space": by_space,
        "offchip_bytes": {
            "lpddr5": lpddr5_bytes,
            "hb_wmem": hb_wmem_bytes,
            "total": total_offchip,
        },
        "onchip_bytes": {
            "global_sram": by_space.get("GLOBAL_SRAM", {}),
            "local_sram": {
                "read": accumulator.local_sram_read_bytes,
                "write": accumulator.local_sram_write_bytes,
            },
            "register_file": {
                "read": accumulator.rf_read_bytes,
                "write": accumulator.rf_write_bytes,
            },
            "cluster_weight_buffer": {
                "read": accumulator.weight_buffer_read_bytes,
                "write": accumulator.weight_buffer_write_bytes,
            },
        },
        "dual_memory_lower_bound_s": t_dual_min_s,
        "effective_external_bandwidth_gbs": effective_bw_gbs,
        "event_volume": {
            "events_processed": events_processed,
            "trace_records": trace_records,
            "peak_live_tokens": int(kernel.peak_token_count),
            "retired_tokens": int(kernel.retired_token_count),
        },
        "busy_ps": {
            "pe_array": accumulator.pe_busy_ps,
            "memory_router": accumulator.memory_busy_ps,
            "vector_pipeline": accumulator.vector_busy_ps,
        },
        "wall_clock_s": wall_s,
        "lowering_wall_s": lowering_wall_s,
        "peak_rss_kb": peak_rss_kb,
        "operator_executions": dict(sorted(dispatcher._operator_executions.items())),
    }


# ---------------------------------------------------------------------------
# SCALE-Sim leg
# ---------------------------------------------------------------------------


def _scalesim_config_text(bw_mode: str, bandwidth: int) -> str:
    interface = "CALC" if bw_mode == "calc" else "USER"
    return "\n".join(
        [
            "[general]",
            "run_name = tvsim_wan_block",
            "",
            "[run_presets]",
            f"InterfaceBandwidth = {interface}",
            "UseRamulatorTrace = False",
            "",
            "[architecture_presets]",
            f"ArrayHeight: {ARRAY_ROWS}",
            f"ArrayWidth: {ARRAY_COLS}",
            f"IfmapSramSzkB: {SCALESIM_SRAM_KIB_PER_BUFFER}",
            f"FilterSramSzkB: {SCALESIM_SRAM_KIB_PER_BUFFER}",
            f"OfmapSramSzkB: {SCALESIM_SRAM_KIB_PER_BUFFER}",
            "IfmapOffset: 0",
            "FilterOffset: 10000000",
            "OfmapOffset: 20000000",
            "Dataflow: os",
            f"Bandwidth: {bandwidth}",
            "ReadRequestBuffer: 60",
            "WriteRequestBuffer: 60",
            "MemoryBanks: 1",
            "",
            "[layout]",
            "IfmapCustomLayout: False",
            "FilterCustomLayout: False",
            "IfmapSRAMBankBandwidth: 10",
            "IfmapSRAMBankNum: 10",
            "IfmapSRAMBankPort: 2",
            "FilterSRAMBankBandwidth: 10",
            "FilterSRAMBankNum: 10",
            "FilterSRAMBankPort: 2",
            "",
            "[sparsity]",
            "SparsitySupport: False",
            "SparseRep: None",
            "OptimizedMapping: False",
            "BlockSize: 4",
            "RandomNumberGeneratorSeed: 40",
        ]
    )


def _count_csv_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def run_scalesim_leg(
    tokens: int,
    bw_mode: str,
    bandwidth: int,
    *,
    verify_trace_io: bool = False,
) -> dict[str, Any]:
    """Run the block's GEMM sequence through SCALE-Sim, layer by layer.

    Layers are driven individually so each layer's operand/demand/trace
    matrices are released before the next layer builds its own; the stock
    ``simulator.run()`` keeps every layer object alive for the whole network.
    """

    from scalesim.scale_sim import scalesim
    from scalesim.single_layer_sim import single_layer_sim

    _gemm_ir, layers = build_gemm_only_block(tokens)

    scratch = Path(tempfile.mkdtemp(prefix=f"tvsim_core-scalesim-{tokens}-{bw_mode}-"))
    topology = scratch / "topology.csv"
    config = scratch / "config.cfg"
    topology.write_text(
        "Layer, M, N, K\n"
        + "".join(
            f"{layer['layer']}, {layer['m']}, {layer['n']}, {layer['k']},\n"
            for layer in layers
        ),
        encoding="utf-8",
    )
    config.write_text(_scalesim_config_text(bw_mode, bandwidth), encoding="utf-8")

    simulator = scalesim(
        save_disk_space=True,
        verbose=False,
        config=str(config),
        topology=str(topology),
        input_type_gemm=True,
    )

    per_layer: list[dict[str, Any]] = []
    trace_io_check: dict[str, Any] | None = None
    wall_start = perf_counter()
    for layer_id, layer in enumerate(layers):
        layer_sim = single_layer_sim()
        layer_sim.set_params(
            layer_id=layer_id,
            config_obj=simulator.config,
            topology_obj=simulator.topo,
            verbose=False,
        )
        layer_start = perf_counter()
        layer_sim.run()
        layer_wall_s = perf_counter() - layer_start
        compute_items = layer_sim.get_compute_report_items()
        detail = layer_sim.get_detail_report_items()
        memory_system = layer_sim.memory_system
        sram_rows = sum(
            int(matrix.shape[0])
            for matrix in memory_system.get_sram_trace_matrices()
        )
        dram_rows = 0
        for matrix in memory_system.get_dram_trace_matrices():
            if matrix is not None:
                dram_rows += int(matrix.shape[0])

        if verify_trace_io and layer_id == 0:
            layer_dir = scratch / "trace_check"
            layer_dir.mkdir(parents=True, exist_ok=True)
            layer_sim.save_traces(str(layer_dir))
            csv_rows = sum(
                _count_csv_lines(path) for path in sorted(layer_dir.rglob("*.csv"))
            )
            trace_io_check = {
                "layer": layer["layer"],
                "csv_trace_rows": csv_rows,
                "matrix_trace_rows": sram_rows + dram_rows,
                "match": csv_rows == sram_rows + dram_rows,
            }

        per_layer.append(
            {
                "layer": layer["layer"],
                "m": layer["m"],
                "n": layer["n"],
                "k": layer["k"],
                "macs": layer["macs"],
                "total_cycles": int(compute_items[0]),
                "stall_cycles": int(compute_items[1]),
                "overall_util_percent": float(compute_items[2]),
                "mapping_eff_percent": float(compute_items[3]),
                "compute_util_percent": float(compute_items[4]),
                "sram_ifmap_reads": int(detail[2]),
                "sram_filter_reads": int(detail[5]),
                "sram_ofmap_writes": int(detail[8]),
                "dram_ifmap_reads": int(detail[11]),
                "dram_filter_reads": int(detail[14]),
                "dram_ofmap_writes": int(detail[17]),
                "sram_trace_rows": sram_rows,
                "dram_trace_rows": dram_rows,
                "wall_clock_s": layer_wall_s,
            }
        )
        del layer_sim
        gc.collect()
        print(
            f"  [scalesim {bw_mode} T={tokens}] layer {layer_id + 1}/{len(layers)} "
            f"{layer['layer']}: cycles={compute_items[0]} wall={layer_wall_s:.2f}s",
            flush=True,
        )

    wall_s = perf_counter() - wall_start
    peak_rss_kb = _peak_rss_kb()

    total_cycles = sum(item["total_cycles"] for item in per_layer)
    stall_cycles = sum(item["stall_cycles"] for item in per_layer)
    dram_read_words = sum(
        item["dram_ifmap_reads"] + item["dram_filter_reads"] for item in per_layer
    )
    dram_write_words = sum(item["dram_ofmap_writes"] for item in per_layer)
    sram_read_words = sum(
        item["sram_ifmap_reads"] + item["sram_filter_reads"] for item in per_layer
    )
    sram_write_words = sum(item["sram_ofmap_writes"] for item in per_layer)
    sram_trace_rows = sum(item["sram_trace_rows"] for item in per_layer)
    dram_trace_rows = sum(item["dram_trace_rows"] for item in per_layer)

    result = {
        "tokens": tokens,
        "simulator": "scalesim",
        "config": f"scalesim_{bw_mode}",
        "bw_mode": bw_mode,
        "bandwidth_words_per_cycle": (None if bw_mode == "calc" else bandwidth),
        "makespan_cycles": total_cycles,
        "stall_cycles": stall_cycles,
        "makespan_ps": total_cycles * 1000,
        "cycle_ps": 1000,
        "clock_hz": 1e9,
        "clock_note": (
            "SCALE-Sim reports cycles; at TVSim's 1 GHz design point one cycle "
            "equals 1000 ps"
        ),
        "gemm_macs": sum(layer["macs"] for layer in layers),
        "layer_count": len(layers),
        "traffic_words": {
            "note": "SCALE-Sim word = 1 byte",
            "dram_read": dram_read_words,
            "dram_write": dram_write_words,
            "dram_total": dram_read_words + dram_write_words,
            "sram_read": sram_read_words,
            "sram_write": sram_write_words,
        },
        "event_volume": {
            "sram_trace_rows": sram_trace_rows,
            "dram_trace_rows": dram_trace_rows,
            "trace_rows_total": sram_trace_rows + dram_trace_rows,
        },
        "wall_clock_s": wall_s,
        "peak_rss_kb": peak_rss_kb,
        "per_layer": per_layer,
    }
    if trace_io_check is not None:
        result["trace_io_verification"] = trace_io_check
    return result


def run_trace_io_verification() -> dict[str, Any]:
    """Prove trace-matrix row counts equal written CSV line counts.

    The SCALE-Sim event-volume metric counts the rows of the six per-layer
    trace matrices in memory instead of paying the I/O to write multi-GB CSV
    traces; this check writes the CSVs once for a small GEMM and compares
    line counts.
    """

    from scalesim.scale_sim import scalesim

    scratch = Path(tempfile.mkdtemp(prefix="tvsim_core-scalesim-verify-"))
    topology = scratch / "topology.csv"
    config = scratch / "config.cfg"
    topology.write_text("Layer, M, N, K\nmicro, 96, 128, 160,\n", encoding="utf-8")
    config.write_text(_scalesim_config_text("calc", 100), encoding="utf-8")
    simulator = scalesim(
        save_disk_space=False,
        verbose=False,
        config=str(config),
        topology=str(topology),
        input_type_gemm=True,
    )
    simulator.run_scale(top_path=str(scratch / "outputs"))
    layer = simulator.runner.single_layer_sim_object_list[0]
    matrix_rows = sum(
        int(matrix.shape[0]) for matrix in layer.memory_system.get_sram_trace_matrices()
    ) + sum(
        int(matrix.shape[0])
        for matrix in layer.memory_system.get_dram_trace_matrices()
        if matrix is not None
    )
    csv_rows = sum(
        _count_csv_lines(path)
        for path in sorted((scratch / "outputs").rglob("*.csv"))
        if "TRACE" in path.name
    )
    return {
        "check": "scalesim_trace_matrix_rows_equal_csv_lines",
        "gemm": {"m": 96, "n": 128, "k": 160},
        "matrix_trace_rows": matrix_rows,
        "csv_trace_rows": csv_rows,
        "match": matrix_rows == csv_rows,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _os_demand_rows(m: int, n: int, k: int) -> int:
    """Exact SCALE-Sim OS demand-matrix rows (= best-case cycles) for a GEMM."""

    row_fold = -(-m // ARRAY_ROWS)
    col_fold = -(-n // ARRAY_COLS)
    per_fold = k + (ARRAY_ROWS - 1) + (ARRAY_COLS - 1)
    return row_fold * col_fold * per_fold


def _predict_scalesim(layers: list[dict[str, Any]]) -> dict[str, float]:
    rows = sum(_os_demand_rows(l["m"], l["n"], l["k"]) for l in layers)
    # FFN up-projection dominates the float64 matrix footprint: six copies
    # (three demand + three trace matrices) of rows x 64 columns plus the
    # concat transient.
    ffn_up = max(layers, key=lambda l: _os_demand_rows(l["m"], l["n"], l["k"]))
    ffn_rows = _os_demand_rows(ffn_up["m"], ffn_up["n"], ffn_up["k"])
    predicted_rss = 6 * ffn_rows * (ARRAY_COLS + 1) * 8 * 1.4
    return {"demand_rows": rows, "predicted_peak_rss_bytes": predicted_rss}


def _case_filename(outdir: Path, config: str, tokens: int) -> Path:
    return outdir / f"{config}_t{tokens}.json"


def _write_case(
    outdir: Path,
    leg: dict[str, Any],
    layers: list[dict[str, Any]],
    *,
    dry_run: bool,
) -> Path:
    payload = {
        "evidence_status": "apples_to_apples_simulator_comparison",
        "generated_at": _now_iso(),
        "dry_run": dry_run,
        "case": f"{leg['config']}_t{leg['tokens']}",
        "run_contract": _run_contract(leg["tokens"], layers),
        "workload": {
            "profile": WORKLOAD_PROFILE,
            "hardware_profile": HARDWARE_PROFILE,
            "layers": layers,
        },
        "metrics": leg,
    }
    path = _case_filename(outdir, leg["config"], leg["tokens"])
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _run_leg_subprocess(
    outdir: Path,
    log_handle: Any,
    *cli_args: str,
    timeout_s: int,
) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), *cli_args]
    log_handle.write(f"$ {' '.join(cmd)}\n")
    log_handle.flush()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"leg exceeded its {timeout_s}s budget: {' '.join(cmd)}"
        ) from error
    log_handle.write(completed.stdout)
    log_handle.flush()
    if completed.returncode != 0:
        raise RuntimeError(f"leg failed ({completed.returncode}): {' '.join(cmd)}")
    output_path = Path(cli_args[cli_args.index("--output") + 1])
    return json.loads(output_path.read_text(encoding="utf-8"))


def _leg_at_tokens(
    outdir: Path,
    log_handle: Any,
    tokens: int,
    *,
    budget_s: int,
    dry_run: bool,
) -> dict[str, dict[str, Any]]:
    """Run all three legs at one token count; returns {config: leg}."""

    _gemm_ir, layers = build_gemm_only_block(tokens)
    legs: dict[str, dict[str, Any]] = {}

    tvsim_out = outdir / f".tvsim_raw_t{tokens}.json"
    legs["tvsim_core"] = _run_leg_subprocess(
        outdir,
        log_handle,
        "tvsim_core",
        "--tokens",
        str(tokens),
        "--output",
        str(tvsim_out),
        timeout_s=int(budget_s * 1.5),
    )
    _write_case(outdir, legs["tvsim_core"], layers, dry_run=dry_run)

    eff_bw = max(1, int(legs["tvsim_core"]["effective_external_bandwidth_gbs"]))
    log_handle.write(
        f"T={tokens}: effective external bandwidth = "
        f"{legs['tvsim_core']['effective_external_bandwidth_gbs']:.3f} GB/s "
        f"-> SCALE-Sim USER bandwidth {eff_bw} words/cycle\n"
    )
    log_handle.flush()

    for bw_mode, bandwidth in (("calc", 100), ("user", eff_bw)):
        scalesim_out = outdir / f".scalesim_raw_{bw_mode}_t{tokens}.json"
        extra: list[str] = []
        if dry_run and bw_mode == "calc":
            extra.append("--verify-trace-io")
        legs[f"scalesim_{bw_mode}"] = _run_leg_subprocess(
            outdir,
            log_handle,
            "scalesim",
            "--tokens",
            str(tokens),
            "--bw-mode",
            bw_mode,
            "--bandwidth",
            str(bandwidth),
            "--output",
            str(scalesim_out),
            *extra,
            timeout_s=int(budget_s * 1.5),
        )
        _write_case(outdir, legs[f"scalesim_{bw_mode}"], layers, dry_run=dry_run)
    tvsim_out.unlink(missing_ok=True)
    return legs


def _pick_final_tokens(
    probe_walls: dict[int, dict[str, float]],
    *,
    budget_s: int,
    candidates: tuple[int, ...],
) -> tuple[int, dict[str, Any]]:
    """Pick the largest T whose predicted SCALE-Sim wall fits the budget."""

    probes = sorted(probe_walls)
    small, large = probes[0], probes[-1]
    _, small_layers = build_gemm_only_block(small)
    _, large_layers = build_gemm_only_block(large)
    small_pred = _predict_scalesim(small_layers)
    large_pred = _predict_scalesim(large_layers)
    per_mode: dict[str, dict[str, float]] = {}
    for mode in ("scalesim_calc", "scalesim_user"):
        rows_ratio = large_pred["demand_rows"] / small_pred["demand_rows"]
        wall_ratio = probe_walls[large][mode] / probe_walls[small][mode]
        # wall(T) ~ wall_small * (rows(T)/rows_small)^exponent; the exponent
        # cannot be sub-linear here except for probe noise, so clamp at 1.
        exponent = max(1.0, math.log(wall_ratio) / math.log(rows_ratio))
        per_mode[mode] = {
            "wall_small_s": probe_walls[small][mode],
            "wall_large_s": probe_walls[large][mode],
            "small_tokens": small,
            "large_tokens": large,
            "rows_ratio_small_to_large": rows_ratio,
            "fitted_exponent": exponent,
        }

    def predicted_wall(mode: str, tokens: int) -> float:
        _, layers = build_gemm_only_block(tokens)
        rows = _predict_scalesim(layers)["demand_rows"]
        fit = per_mode[mode]
        return fit["wall_small_s"] * (rows / small_pred["demand_rows"]) ** fit[
            "fitted_exponent"
        ]

    safety = 1.5
    chosen = small
    decision_rows: list[dict[str, Any]] = []
    for tokens in candidates:
        if tokens in probe_walls:
            # Measured probe walls need no extrapolation safety margin.
            predicted = {
                mode: probe_walls[tokens][mode] for mode in per_mode
            }
            margin = 1.0
        else:
            predicted = {mode: predicted_wall(mode, tokens) for mode in per_mode}
            margin = safety
        _, layers = build_gemm_only_block(tokens)
        pred = _predict_scalesim(layers)
        binding_wall = max(predicted.values())
        fits_budget = binding_wall * margin <= budget_s
        fits_rss = pred["predicted_peak_rss_bytes"] <= SCALESIM_RSS_CAP_BYTES
        decision_rows.append(
            {
                "tokens": tokens,
                "predicted_scalesim_wall_s": predicted,
                "wall_safety_margin": margin,
                "predicted_demand_rows": pred["demand_rows"],
                "predicted_peak_rss_bytes": int(pred["predicted_peak_rss_bytes"]),
                "fits_budget_with_margin": fits_budget,
                "fits_rss_cap": fits_rss,
            }
        )
        if fits_budget and fits_rss:
            chosen = max(chosen, tokens)
    return chosen, {
        "probe_wall_scaling": per_mode,
        "safety_factor": safety,
        "budget_s": budget_s,
        "rss_cap_bytes": SCALESIM_RSS_CAP_BYTES,
        "candidates": decision_rows,
        "selected_tokens": chosen,
    }


def cmd_run(args: argparse.Namespace) -> int:
    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "run.log"
    summary: dict[str, Any] = {
        "evidence_status": "apples_to_apples_simulator_comparison_summary",
        "generated_at": _now_iso(),
        "probe_tokens": list(args.probe_tokens),
        "budget_s": args.budget_s,
        "cases": {},
        "scaling": {},
        "dry_run_checks": {},
    }
    with log_path.open("a", encoding="utf-8") as log_handle:
        log_handle.write(f"\n=== comparison run started {_now_iso()} ===\n")
        probe_walls: dict[int, dict[str, float]] = {}
        probe_legs: dict[int, dict[str, dict[str, Any]]] = {}
        for index, tokens in enumerate(args.probe_tokens):
            legs = _leg_at_tokens(
                outdir, log_handle, tokens, budget_s=args.budget_s, dry_run=index == 0
            )
            probe_legs[tokens] = legs
            probe_walls[tokens] = {
                name: leg["wall_clock_s"] for name, leg in legs.items()
            }
            for name, leg in legs.items():
                summary["cases"][f"{leg['config']}_t{tokens}"] = {
                    "file": _case_filename(outdir, leg["config"], tokens).name,
                    "makespan_cycles": leg["makespan_cycles"],
                    "wall_clock_s": leg["wall_clock_s"],
                    "peak_rss_kb": leg["peak_rss_kb"],
                }

        # Dry-run gates from the smallest probe.
        dry_tokens = args.probe_tokens[0]
        dry = probe_legs[dry_tokens]
        _gemm_ir, dry_layers = build_gemm_only_block(dry_tokens)
        analytic_macs = sum(layer["macs"] for layer in dry_layers)
        trace_check = dry["scalesim_calc"].get("trace_io_verification", {})
        summary["dry_run_checks"] = {
            "tokens": dry_tokens,
            "mac_parity": {
                "analytic": analytic_macs,
                "tvsim_core": dry["tvsim_core"]["gemm_macs"],
                "scalesim_calc": dry["scalesim_calc"]["gemm_macs"],
                "scalesim_user": dry["scalesim_user"]["gemm_macs"],
                "match": len(
                    {
                        analytic_macs,
                        dry["tvsim_core"]["gemm_macs"],
                        dry["scalesim_calc"]["gemm_macs"],
                        dry["scalesim_user"]["gemm_macs"],
                    }
                )
                == 1,
            },
            "tvsim_event_crosscheck": {
                "events_processed": dry["tvsim_core"]["event_volume"]["events_processed"],
                "trace_records": dry["tvsim_core"]["event_volume"]["trace_records"],
                "match": (
                    dry["tvsim_core"]["event_volume"]["trace_records"]
                    == dry["tvsim_core"]["event_volume"]["events_processed"]
                ),
                "note": (
                    "every TVSim leg runs a counting trace sink on the "
                    "processed-event path, so trace_records counts exactly "
                    "the events the kernel popped; events_processed counts "
                    "EventKernel.schedule() calls"
                ),
            },
            "scalesim_trace_io_verification": trace_check,
            "user_makespan_ge_calc": (
                dry["scalesim_user"]["makespan_cycles"]
                >= dry["scalesim_calc"]["makespan_cycles"]
            ),
        }
        summary["dry_run_checks"]["all_gates_pass"] = (
            summary["dry_run_checks"]["mac_parity"]["match"]
            and summary["dry_run_checks"]["tvsim_event_crosscheck"]["match"]
            and trace_check.get("match", False)
            and summary["dry_run_checks"]["user_makespan_ge_calc"]
        )

        final_tokens, selection = _pick_final_tokens(
            probe_walls,
            budget_s=args.budget_s,
            candidates=tuple(
                sorted(set(FINAL_TOKEN_CANDIDATES) | set(args.probe_tokens))
            ),
        )
        summary["scaling"] = selection
        log_handle.write(
            f"selected final tokens: {final_tokens} "
            f"(budget {args.budget_s}s)\n"
        )
        log_handle.flush()

        if final_tokens not in probe_legs:
            final_legs = _leg_at_tokens(
                outdir,
                log_handle,
                final_tokens,
                budget_s=int(args.budget_s * 2),
                dry_run=False,
            )
            for name, leg in final_legs.items():
                summary["cases"][f"{leg['config']}_t{final_tokens}"] = {
                    "file": _case_filename(outdir, leg["config"], final_tokens).name,
                    "makespan_cycles": leg["makespan_cycles"],
                    "wall_clock_s": leg["wall_clock_s"],
                    "peak_rss_kb": leg["peak_rss_kb"],
                }
        else:
            final_legs = probe_legs[final_tokens]

        # Headline comparison at the final token count.
        calc = final_legs["scalesim_calc"]
        user = final_legs["scalesim_user"]
        tvsim_core = final_legs["tvsim_core"]
        summary["headline"] = {
            "tokens": final_tokens,
            "makespan_cycles": {
                "tvsim_core": tvsim_core["makespan_cycles"],
                "scalesim_calc": calc["makespan_cycles"],
                "scalesim_user": user["makespan_cycles"],
                "tvsim_vs_calc_ratio": tvsim_core["makespan_cycles"]
                / calc["makespan_cycles"],
                "user_vs_calc_stall_overhead": user["makespan_cycles"]
                / calc["makespan_cycles"],
            },
            "offchip_traffic": {
                "tvsim_bytes": tvsim_core["offchip_bytes"],
                "scalesim_calc_words": calc["traffic_words"],
                "scalesim_user_words": user["traffic_words"],
            },
            "wall_clock_s": {
                "tvsim_core": tvsim_core["wall_clock_s"],
                "scalesim_calc": calc["wall_clock_s"],
                "scalesim_user": user["wall_clock_s"],
                "speedup_calc": calc["wall_clock_s"] / tvsim_core["wall_clock_s"],
                "speedup_user": user["wall_clock_s"] / tvsim_core["wall_clock_s"],
            },
            "peak_rss": {
                "tvsim_kb": tvsim_core["peak_rss_kb"],
                "scalesim_calc_kb": calc["peak_rss_kb"],
                "scalesim_user_kb": user["peak_rss_kb"],
            },
            "event_volume": {
                "tvsim_events_processed": tvsim_core["event_volume"]["events_processed"],
                "scalesim_calc_trace_rows": calc["event_volume"]["trace_rows_total"],
                "scalesim_user_trace_rows": user["event_volume"]["trace_rows_total"],
                "ratio_calc": calc["event_volume"]["trace_rows_total"]
                / tvsim_core["event_volume"]["events_processed"],
            },
            "effective_external_bandwidth_gbs": tvsim_core[
                "effective_external_bandwidth_gbs"
            ],
        }
        log_handle.write(f"=== comparison run finished {_now_iso()} ===\n")

    summary_path = outdir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"summary -> {summary_path}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def summarize_evidence_dir(outdir: Path) -> dict[str, Any]:
    """Assemble summary.json from the per-case evidence JSONs in ``outdir``.

    Safe to run while a study is still in flight: token counts with fewer
    than the three legs are reported as partial instead of being compared.
    """

    cases: dict[str, dict[str, Any]] = {}
    for path in sorted(outdir.glob("*.json")):
        if path.name.startswith(".") or path.name == "summary.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "case" not in payload or "metrics" not in payload:
            continue  # sidecar evidence (e.g. trace-io verification)
        metrics = payload["metrics"]
        cases[payload["case"]] = {
            "file": path.name,
            "tokens": metrics["tokens"],
            "config": metrics["config"],
            "makespan_cycles": metrics["makespan_cycles"],
            "wall_clock_s": metrics["wall_clock_s"],
            "peak_rss_kb": metrics["peak_rss_kb"],
            "gemm_macs": metrics["gemm_macs"],
            "metrics": metrics,
            "run_contract": payload.get("run_contract"),
        }

    by_tokens: dict[int, dict[str, dict[str, Any]]] = {}
    for name, case in cases.items():
        by_tokens.setdefault(case["tokens"], {})[case["config"]] = case

    expected_configs = {"tvsim_single_core_tile_events", "scalesim_calc", "scalesim_user"}
    complete_tokens = sorted(
        tokens
        for tokens, group in by_tokens.items()
        if expected_configs <= set(group)
    )
    partial_tokens = sorted(set(by_tokens) - set(complete_tokens))

    # Dry-run gates at the smallest token count with both simulators present.
    gates: dict[str, Any] = {}
    gate_tokens = min(by_tokens) if by_tokens else None
    if gate_tokens is not None:
        group = by_tokens[gate_tokens]
        macs = {config: case["gemm_macs"] for config, case in group.items()}
        tvsim_case = group.get("tvsim_single_core_tile_events")
        gates = {
            "tokens": gate_tokens,
            "mac_parity": {
                "by_config": macs,
                "match": len(set(macs.values())) == 1,
            },
            "tvsim_event_crosscheck": (
                {
                    "events_processed": tvsim_case["metrics"]["event_volume"][
                        "events_processed"
                    ],
                    "trace_records": tvsim_case["metrics"]["event_volume"][
                        "trace_records"
                    ],
                    "match": (
                        tvsim_case["metrics"]["event_volume"]["events_processed"]
                        == tvsim_case["metrics"]["event_volume"]["trace_records"]
                    ),
                }
                if tvsim_case is not None
                else {}
            ),
            "user_makespan_ge_calc": (
                group["scalesim_user"]["makespan_cycles"]
                >= group["scalesim_calc"]["makespan_cycles"]
                if {"scalesim_calc", "scalesim_user"} <= set(group)
                else None
            ),
        }
        gates["all_gates_pass"] = all(
            value is not False and (not isinstance(value, dict) or value.get("match", True))
            for value in gates.values()
            if not isinstance(value, int)
        )

    scaling = {
        config: [
            {
                "tokens": case["tokens"],
                "wall_clock_s": case["wall_clock_s"],
                "peak_rss_kb": case["peak_rss_kb"],
                "makespan_cycles": case["makespan_cycles"],
            }
            for case in sorted(
                (c for c in cases.values() if c["config"] == config),
                key=lambda c: c["tokens"],
            )
        ]
        for config in sorted({c["config"] for c in cases.values()})
    }

    headline: dict[str, Any] = {}
    if complete_tokens:
        tokens = complete_tokens[-1]
        group = by_tokens[tokens]
        tvsim_core = group["tvsim_single_core_tile_events"]["metrics"]
        calc = group["scalesim_calc"]["metrics"]
        user = group["scalesim_user"]["metrics"]
        headline = {
            "tokens": tokens,
            "makespan_cycles": {
                "tvsim_core": tvsim_core["makespan_cycles"],
                "scalesim_calc": calc["makespan_cycles"],
                "scalesim_user": user["makespan_cycles"],
                "tvsim_vs_calc_ratio": tvsim_core["makespan_cycles"]
                / calc["makespan_cycles"],
                "user_vs_calc_stall_overhead": user["makespan_cycles"]
                / calc["makespan_cycles"],
                "tvsim_pe_busy_cycles": tvsim_core["busy_ps"]["pe_array"] // 1000,
            },
            "offchip_traffic": {
                "tvsim_bytes": tvsim_core["offchip_bytes"],
                "scalesim_calc_words": calc["traffic_words"],
                "scalesim_user_words": user["traffic_words"],
            },
            "wall_clock_s": {
                "tvsim_core": tvsim_core["wall_clock_s"],
                "scalesim_calc": calc["wall_clock_s"],
                "scalesim_user": user["wall_clock_s"],
                "speedup_calc": calc["wall_clock_s"] / tvsim_core["wall_clock_s"],
                "speedup_user": user["wall_clock_s"] / tvsim_core["wall_clock_s"],
            },
            "peak_rss": {
                "tvsim_kb": tvsim_core["peak_rss_kb"],
                "scalesim_calc_kb": calc["peak_rss_kb"],
                "scalesim_user_kb": user["peak_rss_kb"],
            },
            "event_volume": {
                "tvsim_events_processed": tvsim_core["event_volume"]["events_processed"],
                "scalesim_calc_trace_rows": calc["event_volume"]["trace_rows_total"],
                "scalesim_user_trace_rows": user["event_volume"]["trace_rows_total"],
                "ratio_calc": calc["event_volume"]["trace_rows_total"]
                / tvsim_core["event_volume"]["events_processed"],
            },
            "effective_external_bandwidth_gbs": tvsim_core[
                "effective_external_bandwidth_gbs"
            ],
        }

    summary = {
        "evidence_status": "apples_to_apples_simulator_comparison_summary",
        "status": (
            "partial_study_in_flight" if partial_tokens or not headline else "complete"
        ),
        "generated_at": _now_iso(),
        "run_contract": next(iter(cases.values()))["run_contract"] if cases else None,
        "cases": {
            name: {key: value for key, value in case.items() if key != "metrics" and key != "run_contract"}
            for name, case in cases.items()
        },
        "complete_token_counts": complete_tokens,
        "partial_token_counts": partial_tokens,
        "dry_run_checks": gates,
        "scaling": scaling,
        "headline": headline,
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tvsim_parser = sub.add_parser("tvsim_core", help="run one single-core TVSim leg")
    tvsim_parser.add_argument("--tokens", type=int, required=True)
    tvsim_parser.add_argument("--output", type=Path, required=True)

    scalesim_parser = sub.add_parser("scalesim", help="run one SCALE-Sim leg")
    scalesim_parser.add_argument("--tokens", type=int, required=True)
    scalesim_parser.add_argument("--bw-mode", choices=("calc", "user"), required=True)
    scalesim_parser.add_argument("--bandwidth", type=int, default=100)
    scalesim_parser.add_argument("--verify-trace-io", action="store_true")
    scalesim_parser.add_argument("--output", type=Path, required=True)

    run_parser = sub.add_parser("run", help="full orchestrated study")
    run_parser.add_argument(
        "--probe-tokens", type=int, nargs="+", default=list(PROBE_TOKENS_DEFAULT)
    )
    run_parser.add_argument("--budget-s", type=int, default=DEFAULT_BUDGET_S)
    run_parser.add_argument("--outdir", type=Path, default=EVIDENCE_DIR)

    verify_parser = sub.add_parser(
        "verify-trace-io",
        help=(
            "prove that trace-matrix row counts equal CSV trace line counts "
            "on a single small GEMM (cheap standalone check)"
        ),
    )
    verify_parser.add_argument("--output", type=Path, required=True)

    summarize_parser = sub.add_parser(
        "summarize",
        help=(
            "assemble summary.json from whatever per-case evidence JSONs "
            "currently exist in the output directory (safe to run while a "
            "larger study is still in flight; the orchestrator overwrites it "
            "with the complete version when it finishes)"
        ),
    )
    summarize_parser.add_argument("--outdir", type=Path, default=EVIDENCE_DIR)

    args = parser.parse_args(argv)

    if args.command == "summarize":
        summary = summarize_evidence_dir(args.outdir)
        print(f"summary ({summary['status']}) -> {args.outdir / 'summary.json'}")
        return 0

    if args.command in ("tvsim_core", "scalesim"):
        if args.tokens > MAX_COMPARISON_TOKENS:
            raise SystemExit(
                f"tokens={args.tokens} exceeds MAX_COMPARISON_TOKENS="
                f"{MAX_COMPARISON_TOKENS}; larger scales are covered by "
                f"extrapolation, not measured runs"
            )

    if args.command == "tvsim_core":
        result = run_tvsim_leg(args.tokens)
    elif args.command == "scalesim":
        result = run_scalesim_leg(
            args.tokens,
            args.bw_mode,
            args.bandwidth,
            verify_trace_io=args.verify_trace_io,
        )
    elif args.command == "verify-trace-io":
        result = run_trace_io_verification()
    else:
        return cmd_run(args)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.command == "verify-trace-io":
        print(f"trace-io verification match={result['match']} -> {args.output}")
        return 0 if result["match"] else 1
    print(
        f"{result['config']} T={result['tokens']}: "
        f"makespan={result['makespan_cycles']} cycles, "
        f"wall={result['wall_clock_s']:.2f}s, rss={result['peak_rss_kb']}KB "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
