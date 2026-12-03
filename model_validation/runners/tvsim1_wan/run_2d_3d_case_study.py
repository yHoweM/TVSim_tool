#!/usr/bin/env python3
"""Run one deterministic JSA 2D/3D Wan case and write auditable evidence."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.inputs import load_ai_workload_config, load_hardware_config


MODEL_PROFILES = {
    "1.3b": "wan21_1_3b_480p",
    "14b": "wan21_14b_480p",
}
HARDWARE_PROFILES = {
    "2d": "modeled_asic_2d",
    "3d": "modeled_asic_3d",
}
EVIDENCE_DIR = ROOT / "model_validation" / "evidence"
SIMULATION_AGGREGATION_BYTES = 64


def _digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _scope_contract(workload: Any, scope: str) -> tuple[str, int, str]:
    if scope == "warmup-step":
        return "W", 1, "one_full_compute_warmup_step"
    return (
        workload.cachedit.schedule_pattern,
        workload.cachedit.warmup_steps,
        "full_50_step_cachedit_replay",
    )


def run_case(
    model: str,
    architecture: str,
    scope: str = "warmup-step",
    *,
    lpddr5_bandwidth_gbs: float | None = None,
    hbf_bandwidth_gbs: float | None = None,
    lpddr5_capacity_gb: float | None = None,
    lpddr5_resident_gb: float | None = None,
    global_sram_capacity_mb: float | None = None,
    simulation_aggregation_bytes: int = SIMULATION_AGGREGATION_BYTES,
    aggregate_folds: bool = False,
    coarse_gemm: bool = False,
    coarse_vector: bool = False,
    memory_timing_mode: str = "tile_events",
    tile_buffer_slots: int = 2,
    pe_backend: str = "event_driven",
    schedule_pattern_override: str | None = None,
    warmup_steps_override: int | None = None,
    scope_name_override: str | None = None,
    static_full_compute: bool = False,
    naive_global_cache: bool = False,
) -> dict[str, Any]:
    """Run one paired-case leg with explicit, evidence-visible overrides.

    Bandwidth uses decimal GB/s and capacity/residency use decimal GB, matching
    the public hardware profiles.  The defaults reproduce the frozen paper
    case; sensitivity runners override only the named parameters.
    """

    if simulation_aggregation_bytes <= 0:
        raise ValueError("simulation_aggregation_bytes must be positive")
    if memory_timing_mode not in {"operator_envelope", "tile_events"}:
        raise ValueError("memory_timing_mode must be operator_envelope or tile_events")
    if pe_backend not in {"event_driven", "hierarchical"}:
        raise ValueError("pe_backend must be event_driven or hierarchical")
    if pe_backend == "hierarchical" and memory_timing_mode != "operator_envelope":
        raise ValueError(
            "hierarchical production projection currently requires operator_envelope; "
            "tile_events is reserved for local full-event validation"
        )
    if tile_buffer_slots <= 0:
        raise ValueError("tile_buffer_slots must be positive")
    for name, value in (
        ("lpddr5_bandwidth_gbs", lpddr5_bandwidth_gbs),
        ("hbf_bandwidth_gbs", hbf_bandwidth_gbs),
        ("lpddr5_capacity_gb", lpddr5_capacity_gb),
        ("lpddr5_resident_gb", lpddr5_resident_gb),
        ("global_sram_capacity_mb", global_sram_capacity_mb),
    ):
        if value is not None and value < 0:
            raise ValueError(f"{name} must be non-negative")
    if lpddr5_bandwidth_gbs == 0 or hbf_bandwidth_gbs == 0:
        raise ValueError("memory bandwidth overrides must be positive")

    workload_name = MODEL_PROFILES[model]
    hardware_name = HARDWARE_PROFILES[architecture]
    workload = load_ai_workload_config(workload_name)
    hardware = load_hardware_config(hardware_name)
    schedule_pattern, warmup_steps, scope_name = _scope_contract(workload, scope)
    if schedule_pattern_override is not None:
        schedule_pattern = schedule_pattern_override
        if warmup_steps_override is not None:
            warmup_steps = warmup_steps_override
    if scope_name_override is not None:
        scope_name = scope_name_override

    execution = WanExecutionConfig.from_workload_and_hardware(
        workload,
        hardware=hardware,
    )
    default_resident_gb = workload.weight_footprint_gb if architecture == "2d" else 0.0
    resident_gb = default_resident_gb if lpddr5_resident_gb is None else lpddr5_resident_gb
    resident_bytes = int(resident_gb * 1e9)
    capacity_bytes = (
        execution.lpddr5_capacity_bytes
        if lpddr5_capacity_gb is None
        else int(lpddr5_capacity_gb * 1e9)
    )
    execution = replace(
        execution,
        schedule_pattern=schedule_pattern,
        warmup_steps=warmup_steps,
        pe_backend=pe_backend,
        aggregate_folds=aggregate_folds,
        coarse_gemm=coarse_gemm,
        coarse_vector=coarse_vector,
        memory_timing_mode=memory_timing_mode,
        tile_buffer_slots=tile_buffer_slots,
        static_full_compute=static_full_compute,
        naive_global_cache=naive_global_cache,
        lpddr5_bandwidth_bytes_per_ps=(
            execution.lpddr5_bandwidth_bytes_per_ps
            if lpddr5_bandwidth_gbs is None
            else lpddr5_bandwidth_gbs / 1e3
        ),
        hb_wmem_bandwidth_bytes_per_ps=(
            execution.hb_wmem_bandwidth_bytes_per_ps
            if hbf_bandwidth_gbs is None
            else hbf_bandwidth_gbs / 1e3
        ),
        lpddr5_capacity_bytes=capacity_bytes,
        lpddr5_resident_bytes=resident_bytes,
        sram_capacity_bytes=(
            execution.sram_capacity_bytes
            if global_sram_capacity_mb is None
            else int(global_sram_capacity_mb * 1024 * 1024)
        ),
    )
    base_resource_config = ResourceGraphConfig.from_hardware_config(
        hardware,
        dtype=execution.gemm_compute_dtype,
        dma_burst_bytes=simulation_aggregation_bytes,
    )
    resource_config = replace(
        base_resource_config,
        retain_event_history=False,
        sram_capacity_bytes=(
            base_resource_config.sram_capacity_bytes
            if global_sram_capacity_mb is None
            else int(global_sram_capacity_mb * 1024 * 1024)
        ),
    )
    resource_graph = ResourceGraph(resource_config)
    scheduler = RoundRobinScheduler(resource_graph.num_cores)

    result = WanDispatcher(
        workload.to_wan_config(),
        execution,
        trace_enabled=False,
        resource_graph=resource_graph,
        scheduler=scheduler,
    ).run()

    architecture_label = "3D-HBF" if architecture == "3d" else "2D baseline"
    return {
        "evidence_status": (
            "tile_event_hardware_path"
            if memory_timing_mode == "tile_events"
            else (
                "hierarchical_operator_envelope_production_projection"
                if pe_backend == "hierarchical"
                else "operator_memory_envelope_diagnostic"
            )
        ),
        "model": workload.model["name"],
        "config": architecture_label,
        "simulation_scope": scope_name,
        "makespan_ps": result.makespan_ps,
        "makespan_s": result.makespan_ps * 1e-12,
        "busy_ps_by_resource": result.busy_ps_by_resource,
        "gemm_macs": result.gemm_macs,
        "vector_elements": result.vector_elements,
        "vector_ops_by_opcode": result.vector_ops_by_opcode,
        "traffic_bytes": result.memory_bytes_by_space,
        "local_sram_read_bytes": result.local_sram_read_bytes,
        "local_sram_write_bytes": result.local_sram_write_bytes,
        "rf_read_bytes": result.rf_read_bytes,
        "rf_write_bytes": result.rf_write_bytes,
        "weight_buffer_read_bytes": result.weight_buffer_read_bytes,
        "weight_buffer_write_bytes": result.weight_buffer_write_bytes,
        "executed_blocks_by_state": result.executed_blocks_by_state,
        "naive_stale_hit_executions": result.naive_stale_hit_executions,
        "naive_stale_tensor_loads": result.naive_stale_tensor_loads,
        "run_contract": {
            "workload_profile": workload_name,
            "workload_digest_sha256": _digest(workload.raw),
            "hardware_profile": hardware_name,
            "hardware_digest_sha256": _digest(hardware.raw),
            "visual_tokens": workload.visual_tokens,
            "workload_denoise_steps": workload.denoise_steps,
            "simulated_steps": len(schedule_pattern),
            "schedule_pattern": schedule_pattern,
            "cfg_branches": workload.cfg_branches,
            "attention_backend": workload.attention.backend,
            "attention_mode": execution.attention_mode,
            "attention_kv_tile": execution.attention_kv_tile,
            "gemm_compute_dtype": execution.gemm_compute_dtype,
            "weight_storage_dtype": workload.precision.weight_storage,
            "activation_dtype": workload.precision.activation,
            "kv_cache_dtype": workload.precision.kv_cache,
            "norm_residual_dtype": workload.precision.norm_residual,
            "pe_backend": execution.pe_backend,
            "fidelity_mode": (
                "full_event_tile_memory_local_validation"
                if memory_timing_mode == "tile_events"
                else (
                    "hierarchical_operator_envelope_production_projection"
                    if pe_backend == "hierarchical"
                    else "event_driven_operator_envelope_diagnostic"
                )
            ),
            "full_event_reference_scope": "local fixtures only; no production full-event reference",
            "compute_cores": resource_graph.num_cores,
            "scheduler": "round_robin_tile_to_core",
            "system_dma_channels": len(resource_graph.system_dma_channels),
            "simulation_aggregation_bytes": simulation_aggregation_bytes,
            "memory_timing_mode": execution.memory_timing_mode,
            "tile_buffer_slots": execution.tile_buffer_slots,
            "retain_event_history": resource_config.retain_event_history,
            "noc_credits": resource_config.noc_credits,
            "noc_latency_ps": resource_config.noc_latency_ps,
            "noc_link_bytes_per_cycle": resource_config.noc_link_bytes_per_cycle,
            "coarse_gemm": execution.coarse_gemm,
            "static_full_compute": execution.static_full_compute,
            "naive_global_cache": execution.naive_global_cache,
            "coarse_partitions": resource_graph.num_cores,
            "aggregate_folds": execution.aggregate_folds,
            "lpddr5_bandwidth_gbs": execution.lpddr5_bandwidth_bytes_per_ps * 1e3,
            "hbf_bandwidth_gbs": execution.hb_wmem_bandwidth_bytes_per_ps * 1e3,
            "lpddr5_capacity_bytes": execution.lpddr5_capacity_bytes,
            "lpddr5_resident_bytes": execution.lpddr5_resident_bytes,
            "capacity_unit": "decimal_GB",
            "shared_lpddr5_2d": execution.shared_lpddr5_2d,
            "global_sram_bytes": execution.sram_capacity_bytes,
            "local_sram_bytes_per_core": execution.local_sram_capacity_bytes,
            "cluster_weight_buffer_total_bytes": execution.cluster_weight_buffer_capacity_bytes,
            "cluster_weight_buffer_bytes_each": (
                hardware.cluster_weight_buffer_capacity_kb_each * 1024
            ),
            "cluster_weight_buffer_count": hardware.cluster_weight_buffer_count,
            "cluster_weight_buffer_model": (
                "timed_tile_accesses"
                if memory_timing_mode == "tile_events"
                else "operator_level_transfer"
            ),
            "memory_timing_scope": (
                {
                    "offchip_tensor_fetch": "task_region_streaming",
                    "offchip_output_writeback": "task_region_streaming",
                    "physical_transaction_bytes": simulation_aggregation_bytes,
                    "global_sram_residency": "bounded_refcount_lru",
                    "weight_buffer_residency": (
                        "bounded_refcount_lru"
                        if execution.cluster_weight_buffer_capacity_bytes > 0
                        else "absent"
                    ),
                    "tile_global_local_rf_timing_events": True,
                    "finite_buffer_slots": tile_buffer_slots,
                    "compute_memory_overlap": tile_buffer_slots > 1,
                }
                if memory_timing_mode == "tile_events"
                else {
                    "offchip_and_staging": "operator_level_envelope",
                    "tile_local_sram_rf_action_counts": True,
                    "tile_local_sram_rf_timing_events": False,
                    "compute_memory_overlap": False,
                }
            ),
            "parameter_overrides": {
                "lpddr5_bandwidth_gbs": lpddr5_bandwidth_gbs,
                "hbf_bandwidth_gbs": hbf_bandwidth_gbs,
                "lpddr5_capacity_gb": lpddr5_capacity_gb,
                "lpddr5_resident_gb": lpddr5_resident_gb,
                "global_sram_capacity_mb": global_sram_capacity_mb,
            },
        },
    }


def _default_output(
    model: str,
    architecture: str,
    scope: str,
    pe_backend: str = "event_driven",
) -> Path:
    model_label = "wan21_1_3b_480p" if model == "1.3b" else "wan21_14b_480p"
    scope_label = "warmup_step" if scope == "warmup-step" else "full_inference"
    architecture_label = "3d_hbf" if architecture == "3d" else "2d_lpddr5"
    suffix = "" if pe_backend == "event_driven" else f"_{pe_backend}_production"
    return EVIDENCE_DIR / f"{model_label}_{scope_label}_{architecture_label}{suffix}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_PROFILES), required=True)
    parser.add_argument("--architecture", choices=sorted(HARDWARE_PROFILES), required=True)
    parser.add_argument(
        "--scope",
        choices=("warmup-step", "full-inference"),
        default="warmup-step",
        help="explicit simulation scope; the JSA table currently uses one warmup step",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lpddr5-bandwidth-gbs", type=float)
    parser.add_argument("--hbf-bandwidth-gbs", type=float)
    parser.add_argument("--lpddr5-capacity-gb", type=float)
    parser.add_argument("--lpddr5-resident-gb", type=float)
    parser.add_argument("--global-sram-capacity-mb", type=float)
    parser.add_argument(
        "--simulation-aggregation-bytes",
        type=int,
        default=SIMULATION_AGGREGATION_BYTES,
    )
    parser.add_argument(
        "--memory-timing-mode",
        choices=("tile_events", "operator_envelope"),
        default="tile_events",
    )
    parser.add_argument("--tile-buffer-slots", type=int, default=2)
    parser.add_argument(
        "--pe-backend",
        choices=("event_driven", "hierarchical"),
        default="event_driven",
        help="production projection backend; hierarchical is the scalable paper path",
    )
    args = parser.parse_args(argv)

    payload = run_case(
        args.model,
        args.architecture,
        args.scope,
        lpddr5_bandwidth_gbs=args.lpddr5_bandwidth_gbs,
        hbf_bandwidth_gbs=args.hbf_bandwidth_gbs,
        lpddr5_capacity_gb=args.lpddr5_capacity_gb,
        lpddr5_resident_gb=args.lpddr5_resident_gb,
        global_sram_capacity_mb=args.global_sram_capacity_mb,
        simulation_aggregation_bytes=args.simulation_aggregation_bytes,
        memory_timing_mode=args.memory_timing_mode,
        tile_buffer_slots=args.tile_buffer_slots,
        pe_backend=args.pe_backend,
        aggregate_folds=args.memory_timing_mode == "operator_envelope",
        coarse_gemm=args.memory_timing_mode == "operator_envelope",
        coarse_vector=args.memory_timing_mode == "operator_envelope",
    )
    output = args.output or _default_output(
        args.model, args.architecture, args.scope, args.pe_backend
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"{payload['model']} {payload['config']}: "
        f"{payload['makespan_s']:.6f} s -> {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
