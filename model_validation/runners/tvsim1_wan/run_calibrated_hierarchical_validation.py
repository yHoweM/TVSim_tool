#!/usr/bin/env python3
"""Calibrate the scalable Wan path against runnable full-event workloads.

The reference leg uses uncompressed ``tile_events``.  The scalable leg uses
the existing hierarchical PE backend inside the operator-level memory
envelope.  This runner deliberately reports every mismatch; its output is a
calibration artifact, not an equivalence certificate.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.inputs import load_hardware_config
from tvsim_core.ir_generator.wan import WanConfig


SCALES = {
    "tokens512": dict(tokens=512, hidden=256, heads=4, head_dim=64, ffn=1024),
    "tokens1024": dict(tokens=1024, hidden=512, heads=8, head_dim=64, ffn=2048),
    "tokens4096": dict(tokens=4096, hidden=1024, heads=16, head_dim=64, ffn=4096),
}


def _wan_config(name: str) -> WanConfig:
    scale = SCALES[name]
    return WanConfig(
        model_name=f"Wan-calibration-{scale['tokens']}",
        visual_tokens=scale["tokens"],
        hidden=scale["hidden"],
        heads=scale["heads"],
        head_dim=scale["head_dim"],
        ffn_hidden=scale["ffn"],
        blocks=1,
        text_len=32,
        text_dim=256,
        cfg_branches=1,
        dtype="bf16",
    )


def _execution(mode: str) -> WanExecutionConfig:
    base = WanExecutionConfig.from_hardware_config("modeled_asic_2d")
    common = dict(
        schedule_pattern="W",
        warmup_steps=1,
        fn_blocks=1,
        attention_mode="fused_tiled",
        attention_kv_tile=64,
        gemm_compute_dtype="int8",
        gemm_element_bytes=1,
        static_weight_element_bytes=2,
        attention_qk_dtype="int8",
        attention_pv_dtype="int8",
        attention_element_bytes=1,
        norm_residual_dtype="bf16",
        kv_cache_dtype="int8",
    )
    if mode == "full_event":
        return replace(
            base,
            **common,
            pe_backend="event_driven",
            memory_timing_mode="tile_events",
            aggregate_folds=False,
            coarse_gemm=False,
            coarse_vector=False,
            tile_buffer_slots=2,
        )
    if mode == "hierarchical":
        return replace(
            base,
            **common,
            pe_backend="hierarchical",
            memory_timing_mode="operator_envelope",
            aggregate_folds=False,
            coarse_gemm=False,
            coarse_vector=False,
        )
    raise ValueError(mode)


def _run(scale_name: str, mode: str) -> dict[str, Any]:
    hardware = load_hardware_config("modeled_asic_2d")
    execution = _execution(mode)
    graph = ResourceGraph(
        replace(
            ResourceGraphConfig.from_hardware_config(
                hardware,
                dtype=execution.gemm_compute_dtype,
                dma_burst_bytes=4096,
            ),
            retain_event_history=False,
        )
    )
    start = time.perf_counter()
    result = WanDispatcher(
        _wan_config(scale_name),
        execution,
        trace_enabled=False,
        resource_graph=graph,
        scheduler=RoundRobinScheduler(graph.num_cores),
    ).run()
    return {
        "wall_seconds": time.perf_counter() - start,
        "makespan_ps": result.makespan_ps,
        "gemm_macs": result.gemm_macs,
        "vector_elements": result.vector_elements,
        "vector_ops_by_opcode": result.vector_ops_by_opcode,
        "memory_bytes": result.memory_bytes,
        "traffic_bytes": result.memory_bytes_by_space,
        "local_sram_read_bytes": result.local_sram_read_bytes,
        "local_sram_write_bytes": result.local_sram_write_bytes,
        "rf_read_bytes": result.rf_read_bytes,
        "rf_write_bytes": result.rf_write_bytes,
        "weight_buffer_read_bytes": result.weight_buffer_read_bytes,
        "weight_buffer_write_bytes": result.weight_buffer_write_bytes,
        "busy_ps_by_resource": result.busy_ps_by_resource,
        "executed_blocks_by_state": result.executed_blocks_by_state,
        "operator_executions": result.operator_executions,
        "run_contract": {
            "memory_timing_mode": execution.memory_timing_mode,
            "pe_backend": execution.pe_backend,
            "coarse_gemm": execution.coarse_gemm,
            "coarse_vector": execution.coarse_vector,
            "aggregate_folds": execution.aggregate_folds,
            "transaction_bytes": graph.config.system_dma_burst_bytes,
            "tile_buffer_slots": execution.tile_buffer_slots,
            "cores": graph.num_cores,
        },
    }


EXACT_FIELDS = (
    "gemm_macs",
    "vector_elements",
    "vector_ops_by_opcode",
    "memory_bytes",
    "traffic_bytes",
    "local_sram_read_bytes",
    "local_sram_write_bytes",
    "rf_read_bytes",
    "rf_write_bytes",
    "weight_buffer_read_bytes",
    "weight_buffer_write_bytes",
    "executed_blocks_by_state",
    "operator_executions",
)


def _compare(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    makespan_error = (
        (candidate["makespan_ps"] - reference["makespan_ps"])
        / reference["makespan_ps"]
    )
    return {
        "makespan_ratio_hierarchical_over_full_event": (
            candidate["makespan_ps"] / reference["makespan_ps"]
        ),
        "makespan_signed_error_percent": 100.0 * makespan_error,
        "makespan_absolute_error_percent": 100.0 * abs(makespan_error),
        "exact_checks": {
            field: candidate[field] == reference[field] for field in EXACT_FIELDS
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", nargs="+", choices=tuple(SCALES), default=list(SCALES))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "model_validation/evidence/tvsim1_wan/calibrated_hierarchical_validation.json",
    )
    args = parser.parse_args(argv)

    cases: dict[str, Any] = {}
    for scale_name in args.scales:
        print(f"[{scale_name}] full-event start", flush=True)
        reference = _run(scale_name, "full_event")
        print(f"[{scale_name}] hierarchical start", flush=True)
        candidate = _run(scale_name, "hierarchical")
        comparison = _compare(reference, candidate)
        cases[scale_name] = {
            "workload": SCALES[scale_name],
            "full_event": reference,
            "hierarchical": candidate,
            "comparison": comparison,
        }
        print(
            f"[{scale_name}] full={reference['makespan_ps']} ps "
            f"hier={candidate['makespan_ps']} ps "
            f"APE={comparison['makespan_absolute_error_percent']:.3f}%",
            flush=True,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"evidence_status": "partial_calibration_run", "cases": cases}, indent=2) + "\n",
            encoding="utf-8",
        )

    errors = [case["comparison"]["makespan_absolute_error_percent"] for case in cases.values()]
    exact = {
        field: all(case["comparison"]["exact_checks"][field] for case in cases.values())
        for field in EXACT_FIELDS
    }
    payload = {
        "evidence_status": "full_event_to_hierarchical_calibration",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "one warmup block, one CFG branch, modeled 2D ASIC, fused tiled attention",
        "calibration_policy": "leave-one-scale-out validation must precede production use",
        "summary": {
            "uncalibrated_makespan_mape_percent": sum(errors) / len(errors),
            "uncalibrated_makespan_max_ape_percent": max(errors),
            "all_exact_fields": all(exact.values()),
            "exact_fields": exact,
        },
        "cases": cases,
        "acceptance": {
            "target_mape_percent": 5.0,
            "target_max_ape_percent": 10.0,
            "requires_exact_work_and_traffic_counts": True,
        },
        "not_established": [
            "production Wan 1.3B or 14B makespan",
            "production 2D/3D speedup",
            "production energy or average power",
        ],
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
