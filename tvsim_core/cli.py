"""TVSim command-line entry points."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from tvsim_core.inputs import (
    AIWorkloadConfig,
    load_ai_workload_config,
    load_hardware_config,
)
from tvsim_core.dispatch.dispatcher import (
    WanExecutionConfig,
    run_tiny_dit,
    run_wan,
)


def _dump_result(
    result: Any,
    output: str | None,
    *,
    run_contract: dict[str, Any] | None = None,
) -> int:
    payload = {
        "evidence_status": "tvsim_dispatch",
        "makespan_ps": result.makespan_ps,
        "busy_ps_by_resource": result.busy_ps_by_resource,
        "memory_bytes": result.memory_bytes,
        "gemm_memory_bytes": result.gemm_memory_bytes,
        "vector_memory_bytes": result.vector_memory_bytes,
        "cache_memory_bytes": result.cache_memory_bytes,
        "sram_memory_bytes": result.sram_memory_bytes,
        "gemm_macs": result.gemm_macs,
        "vector_elements": result.vector_elements,
        "executed_blocks_by_state": result.executed_blocks_by_state,
        "operator_executions": result.operator_executions,
        "memory_bytes_by_space": result.memory_bytes_by_space,
        "local_sram_read_bytes": result.local_sram_read_bytes,
        "local_sram_write_bytes": result.local_sram_write_bytes,
        "rf_read_bytes": result.rf_read_bytes,
        "rf_write_bytes": result.rf_write_bytes,
        "weight_buffer_read_bytes": result.weight_buffer_read_bytes,
        "weight_buffer_write_bytes": result.weight_buffer_write_bytes,
        "vector_ops_by_opcode": result.vector_ops_by_opcode,
        "trace_records": len(result.trace_records),
    }
    if run_contract is not None:
        payload["run_contract"] = run_contract
    text = json.dumps(payload, indent=2)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _tiny(args: argparse.Namespace) -> int:
    if args.hardware:
        hw = load_hardware_config(args.hardware)
        wl = load_ai_workload_config(args.config)
        config = wl.to_tiny_dit_config(hardware=hw)
    else:
        config = args.config
    result = run_tiny_dit(config, trace_enabled=args.trace)
    return _dump_result(result, args.output)


def _wan(args: argparse.Namespace) -> int:
    if "/" in args.workload or "\\" in args.workload or args.workload.endswith(".json"):
        path = Path(args.workload)
        wl = AIWorkloadConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    else:
        wl = load_ai_workload_config(args.workload)

    hw = load_hardware_config(args.hardware)
    execution = WanExecutionConfig.from_workload_and_hardware(wl, hardware=hw)
    lpddr5_backend = args.lpddr5_backend or execution.lpddr5_backend
    hb_wmem_backend = args.hb_wmem_backend or execution.hb_wmem_backend
    hb_wmem_hbm3_proxy = hb_wmem_backend == "hbm3_proxy"
    execution = replace(
        execution,
        lpddr5_backend=lpddr5_backend,
        hb_wmem_backend=hb_wmem_backend,
        stage_through_sram=args.stage_through_sram,
    )
    result = run_wan(
        wl.to_wan_config(),
        execution=execution,
        hb_wmem_hbm3_proxy=hb_wmem_hbm3_proxy,
        trace_enabled=args.trace,
    )
    return _dump_result(
        result,
        args.output,
        run_contract={
            "workload_profile": wl.profile_name,
            "hardware_profile": hw.profile_name,
            "visual_tokens": wl.visual_tokens,
            "denoise_steps": wl.denoise_steps,
            "schedule_pattern": execution.schedule_pattern,
            "cfg_branches": wl.cfg_branches,
            "attention_backend": wl.attention.backend,
            "attention_mode": execution.attention_mode,
            "gemm_compute_dtype": execution.gemm_compute_dtype,
            "weight_storage_dtype": wl.precision.weight_storage,
            "norm_residual_dtype": execution.norm_residual_dtype,
            "kv_cache_dtype": execution.kv_cache_dtype,
            "lpddr5_capacity_bytes": execution.lpddr5_capacity_bytes,
            "capacity_unit": "decimal_GB",
            "shared_lpddr5_2d": execution.shared_lpddr5_2d,
            "stage_through_sram": execution.stage_through_sram,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tvsim_core",
        description="Event-driven T2V accelerator simulator",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tiny = subparsers.add_parser("tiny", help="run the traceable tiny-DiT integration workload")
    tiny.add_argument(
        "config",
        help=(
            "tiny workload JSON path or a bare profile name under "
            "tvsim_core/inputs/AIworkload_config (e.g. tiny_dit)"
        ),
    )
    tiny.add_argument(
        "--hardware",
        help=(
            "hardware profile name under tvsim_core/inputs/hardware_config "
            "(default: do not override the workload's embedded hardware)"
        ),
    )
    tiny.add_argument("--output", help="optional JSON output path")
    tiny.add_argument(
        "--no-trace",
        dest="trace",
        action="store_false",
        default=True,
        help="disable event-trace collection to reduce memory/time for Ramulator runs",
    )
    tiny.set_defaults(handler=_tiny)

    wan = subparsers.add_parser("wan", help="run one Wan2.1 transformer block from input configs")
    wan.add_argument(
        "--workload",
        required=True,
        help="workload profile name under tvsim_core/inputs/AIworkload_config",
    )
    wan.add_argument(
        "--hardware",
        default="modeled_asic_3d",
        help="hardware profile name under tvsim_core/inputs/hardware_config",
    )
    wan.add_argument(
        "--lpddr5-backend",
        choices=["fixed", "ramulator"],
        help="override the LPDDR5 backend selected by the hardware profile",
    )
    wan.add_argument(
        "--hb-wmem-backend",
        choices=["fixed", "analytical", "hbm3_proxy"],
        help="override the HB-WMEM backend selected by the hardware profile",
    )
    wan.add_argument(
        "--no-stage-through-sram",
        dest="stage_through_sram",
        action="store_false",
        default=True,
        help="disable SRAM staging and use the direct off-chip-to-PE path",
    )
    wan.add_argument("--output", help="optional JSON output path")
    wan.add_argument(
        "--no-trace",
        dest="trace",
        action="store_false",
        default=True,
        help="disable event-trace collection to reduce memory/time for Ramulator runs",
    )
    wan.set_defaults(handler=_wan)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
