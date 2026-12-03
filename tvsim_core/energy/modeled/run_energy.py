"""Run the action-count x ERT energy model from ``tvsim_core.inputs`` JSON configs.

Usage::

    python -m tvsim_core.energy.modeled.run_energy \\
        --workload tiny_dit \\
        --hardware modeled_asic_3d

Both the workload dimensions and the ERT coefficients are read from JSON: the
workload profile drives the dispatcher (which produces MAC/element/byte counts)
and the hardware profile's ``energy`` section supplies the per-action pJ
coefficients.  When the hardware JSON omits a coefficient the public-ERT
typical value from ``tvsim_core.energy.modeled.public_ert`` is used as a fallback.

The script consumes the per-component tables in the hardware JSON:
``mac_pj_per_op``, ``vector_op_pj_per_instr``, ``vector_rf_pj_per_byte``,
``sram_pj_per_byte``, and ``memory_pj_per_byte``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from tvsim_core.energy.modeled.actions import ActionCounts
from tvsim_core.energy.modeled.model import EnergyBreakdown, EnergyInterval, EnergyModel
from tvsim_core.energy.modeled.public_ert import PUBLIC_ERT, PUBLIC_ERT_CITATIONS
from tvsim_core.inputs import (
    AIWorkloadConfig,
    HardwareConfig,
    list_ai_workload_configs,
    list_hardware_configs,
    load_ai_workload_config,
    load_hardware_config,
)
from tvsim_core.dispatch.dispatcher import WanExecutionConfig, run_tiny_dit, run_wan


def _coerce_interval(typical: float, public: EnergyInterval | None = None) -> EnergyInterval:
    """Build a symmetric uncertainty interval around a typical value."""
    low = typical * 0.5
    high = typical * 2.0
    if public is not None:
        low = min(low, public.low)
        high = max(high, public.high)
    return EnergyInterval(low, typical, high)


def _precision_weight_dt(hw: HardwareConfig) -> str:
    precision = hw.compute.get("precision", {})
    return precision.get("weight", "bf16") if isinstance(precision, dict) else "bf16"


def _ert_from_hardware(hw: HardwareConfig) -> dict[str, EnergyInterval]:
    """Build an ERT dict, preferring hardware-JSON coefficients over public ERT."""
    weight_dt = _precision_weight_dt(hw)
    mac_key = "int8" if weight_dt == "int8" else weight_dt

    ert: dict[str, EnergyInterval] = {}

    # Tensor MAC: prefer the hardware profile, then the public ERT.
    mac_typ = float(
        hw.energy.mac_pj_per_op.get(mac_key)
        or PUBLIC_ERT["mac_bf16"].typical
    )
    ert[f"mac_{weight_dt}"] = _coerce_interval(mac_typ, PUBLIC_ERT.get("mac_bf16"))

    # Vector op: use a representative per-instruction energy.  The dispatcher
    # currently only exports ``vector_elements``, not a per-instruction mix, so
    # we pick bf16_mac if available and otherwise average add/mul/mac.
    vec_table = hw.energy.vector_op_pj_per_instr
    rep_key = f"{weight_dt}_mac"
    if rep_key in vec_table:
        vec_typ = float(vec_table[rep_key])
    elif vec_table:
        vec_typ = sum(vec_table.values()) / len(vec_table)
    else:
        vec_typ = PUBLIC_ERT["vector_op"].typical
    ert["vector_op"] = _coerce_interval(vec_typ, PUBLIC_ERT.get("vector_op"))

    # Off-chip memory: read/write separated by space.
    mem_table = hw.energy.memory_pj_per_byte
    for action, json_keys in (
        ("lpddr5_read_byte", ("lpddr5_read",)),
        ("lpddr5_write_byte", ("lpddr5_write",)),
        ("hb_wmem_read_byte", ("hb_wmem_read",)),
        ("hb_wmem_write_byte", ("hb_wmem_write",)),
    ):
        typical = None
        for key in json_keys:
            if key in mem_table:
                typical = float(mem_table[key])
                break
        if typical is None:
            typical = PUBLIC_ERT[action].typical
        ert[action] = _coerce_interval(typical, PUBLIC_ERT.get(action))

    # On-chip SRAM: local, global, and cluster weight buffer, read/write separated.
    sram_table = hw.energy.sram_pj_per_byte
    for action, json_keys in (
        ("local_sram_read_byte", ("local_read", "sram_read", "read")),
        ("local_sram_write_byte", ("local_write", "sram_write", "write")),
        ("global_sram_read_byte", ("global_read", "sram_read", "read")),
        ("global_sram_write_byte", ("global_write", "sram_write", "write")),
        ("weight_buffer_read_byte", ("local_read", "global_read", "sram_read", "read")),
        ("weight_buffer_write_byte", ("local_write", "global_write", "sram_write", "write")),
    ):
        typical = None
        for key in json_keys:
            if key in sram_table:
                typical = float(sram_table[key])
                break
        if typical is None:
            typical = PUBLIC_ERT["vector_op"].typical  # rough fallback
        ert[action] = _coerce_interval(typical)

    # Vector register file: read/write separated.
    rf_table = hw.energy.vector_rf_pj_per_byte
    for action, json_keys in (
        ("vector_rf_read_byte", ("read",)),
        ("vector_rf_write_byte", ("write",)),
    ):
        typical = None
        for key in json_keys:
            if key in rf_table:
                typical = float(rf_table[key])
                break
        if typical is None:
            typical = PUBLIC_ERT["vector_op"].typical / 10.0  # rough fallback
        ert[action] = _coerce_interval(typical)

    return ert


def _ert_citations(hw: HardwareConfig, ert: dict[str, EnergyInterval]) -> dict[str, str]:
    """Return a citation per action; prefer hardware JSON notes when available."""
    weight_dt = _precision_weight_dt(hw)
    citations: dict[str, str] = {}
    for name in ert:
        if name.startswith("mac_"):
            citations[name] = (
                hw.energy.mac_pj_per_op.get(weight_dt)
                and "hardware JSON energy.mac_pj_per_op"
                or PUBLIC_ERT_CITATIONS.get("mac_bf16", "")
            )
        elif name == "vector_op":
            citations[name] = (
                hw.energy.vector_op_pj_per_instr
                and "hardware JSON energy.vector_op_pj_per_instr (representative bf16_mac)"
                or PUBLIC_ERT_CITATIONS.get("vector_op", "")
            )
        elif name in (
            "lpddr5_read_byte",
            "lpddr5_write_byte",
            "hb_wmem_read_byte",
            "hb_wmem_write_byte",
        ):
            citations[name] = (
                hw.energy.memory_pj_per_byte
                and f"hardware JSON energy.memory_pj_per_byte ({name})"
                or PUBLIC_ERT_CITATIONS.get(name, "")
            )
        elif name in (
            "local_sram_read_byte",
            "local_sram_write_byte",
            "global_sram_read_byte",
            "global_sram_write_byte",
            "weight_buffer_read_byte",
            "weight_buffer_write_byte",
        ):
            citations[name] = (
                hw.energy.sram_pj_per_byte
                and f"hardware JSON energy.sram_pj_per_byte ({name})"
                or PUBLIC_ERT_CITATIONS.get("vector_op", "")
            )
        elif name in ("vector_rf_read_byte", "vector_rf_write_byte"):
            citations[name] = (
                hw.energy.vector_rf_pj_per_byte
                and f"hardware JSON energy.vector_rf_pj_per_byte ({name})"
                or PUBLIC_ERT_CITATIONS.get("vector_op", "")
            )
        else:
            citations[name] = PUBLIC_ERT_CITATIONS.get(name, "")
    return citations


def _load_workload(workload: str) -> AIWorkloadConfig:
    """Load a workload by basename or by explicit JSON path."""
    if "/" in workload or "\\" in workload or workload.endswith(".json"):
        path = Path(workload)
        return AIWorkloadConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return load_ai_workload_config(workload)


def build_action_counts(result: Any, weight_dt: str = "bf16") -> ActionCounts:
    """Translate a ``DispatchResult`` into an action-count ledger."""
    actions = ActionCounts()
    actions.add(f"mac_{weight_dt}", result.gemm_macs, component="pe_array")
    actions.add("vector_op", result.vector_elements, component="vector_pipeline")

    by_space = result.memory_bytes_by_space
    for space, action_prefix in (
        ("LPDDR5", "lpddr5"),
        ("HB-WMEM", "hb_wmem"),
        ("GLOBAL_SRAM", "global_sram"),
    ):
        space_data = by_space.get(space, {"read": 0, "write": 0})
        actions.add(
            f"{action_prefix}_read_byte",
            space_data.get("read", 0),
            component=action_prefix,
        )
        actions.add(
            f"{action_prefix}_write_byte",
            space_data.get("write", 0),
            component=action_prefix,
        )

    # Local SRAM and register-file traffic reported by the compute backends.
    actions.add(
        "local_sram_read_byte",
        getattr(result, "local_sram_read_bytes", 0),
        component="local_sram",
    )
    actions.add(
        "local_sram_write_byte",
        getattr(result, "local_sram_write_bytes", 0),
        component="local_sram",
    )
    actions.add(
        "vector_rf_read_byte",
        getattr(result, "rf_read_bytes", 0),
        component="vector_rf",
    )
    actions.add(
        "vector_rf_write_byte",
        getattr(result, "rf_write_bytes", 0),
        component="vector_rf",
    )
    # Cluster weight buffer traffic (zero when the weight-buffer path is unused).
    actions.add(
        "weight_buffer_read_byte",
        getattr(result, "weight_buffer_read_bytes", 0),
        component="weight_buffer",
    )
    actions.add(
        "weight_buffer_write_byte",
        getattr(result, "weight_buffer_write_bytes", 0),
        component="weight_buffer",
    )
    return actions


def evaluate_energy(
    workload: str,
    hardware: str,
    *,
    lpddr5_backend: str | None = None,
    hb_wmem_backend: str | None = None,
    stage_through_sram: bool | None = None,
) -> dict[str, Any]:
    """Run the dispatcher and evaluate energy for one (workload, hardware) pair."""
    hw = load_hardware_config(hardware)
    wl = _load_workload(workload)
    weight_dt = _precision_weight_dt(hw)

    is_wan = wl.text_len > 0 and wl.text_dim > 0
    if is_wan:
        wan_cfg = wl.to_wan_config()
        execution = WanExecutionConfig.from_workload_and_hardware(wl, hardware=hw)
        overrides: dict[str, Any] = {}
        if lpddr5_backend is not None:
            overrides["lpddr5_backend"] = lpddr5_backend
        if hb_wmem_backend is not None:
            overrides["hb_wmem_backend"] = hb_wmem_backend
        if stage_through_sram is not None:
            overrides["stage_through_sram"] = stage_through_sram
        if overrides:
            execution = dataclasses.replace(execution, **overrides)
        result = run_wan(wan_cfg, execution=execution)
    else:
        tiny_cfg = wl.to_tiny_dit_config(hardware=hw)
        kwargs: dict[str, Any] = {}
        if lpddr5_backend is not None:
            kwargs["lpddr5_backend"] = lpddr5_backend
        if hb_wmem_backend is not None:
            kwargs["hb_wmem_backend"] = hb_wmem_backend
        if stage_through_sram is not None:
            kwargs["stage_through_sram"] = stage_through_sram
        result = run_tiny_dit(tiny_cfg, **kwargs)

    makespan_s = result.makespan_ps / 1e12

    # When the hardware profile declares ERT not applicable (e.g. the RTX 6000D
    # GPU), do NOT synthesize an
    # action-level energy estimate from ASIC ERT coefficients. Return the
    # dispatcher's latency/traffic accounting only and flag energy as N/A.
    if not hw.energy.ert_applicable:
        return {
            "workload": str(workload),
            "hardware": hardware,
            "lpddr5_backend": execution.lpddr5_backend if is_wan else (lpddr5_backend or "fixed"),
            "hb_wmem_backend": execution.hb_wmem_backend if is_wan else (hb_wmem_backend or "fixed"),
            "stage_through_sram": execution.stage_through_sram if is_wan else True,
            "makespan_ps": result.makespan_ps,
            "makespan_ms": result.makespan_ps / 1e9,
            "gemm_macs": result.gemm_macs,
            "vector_elements": result.vector_elements,
            "memory_bytes_by_space": result.memory_bytes_by_space,
            "energy_applicable": False,
            "energy_note": (
                "ERT-based energy is not applicable for this hardware profile; "
                "board power requires a separate external measurement."
            ),
        }

    ert = _ert_from_hardware(hw)
    actions = build_action_counts(result, weight_dt=weight_dt)
    breakdown = EnergyModel(ert, unit="pJ").evaluate(actions)

    avg_power_w = (
        breakdown.total.typical / 1e12 / makespan_s if makespan_s > 0 else 0.0
    )

    return {
        "workload": str(workload),
        "hardware": hardware,
        "lpddr5_backend": execution.lpddr5_backend if is_wan else (lpddr5_backend or "fixed"),
        "hb_wmem_backend": execution.hb_wmem_backend if is_wan else (hb_wmem_backend or "fixed"),
        "stage_through_sram": execution.stage_through_sram if is_wan else True,
        "makespan_ps": result.makespan_ps,
        "makespan_ms": result.makespan_ps / 1e9,
        "gemm_macs": result.gemm_macs,
        "vector_elements": result.vector_elements,
        "memory_bytes_by_space": result.memory_bytes_by_space,
        "local_sram_read_bytes": getattr(result, "local_sram_read_bytes", 0),
        "local_sram_write_bytes": getattr(result, "local_sram_write_bytes", 0),
        "rf_read_bytes": getattr(result, "rf_read_bytes", 0),
        "rf_write_bytes": getattr(result, "rf_write_bytes", 0),
        "weight_buffer_read_bytes": getattr(result, "weight_buffer_read_bytes", 0),
        "weight_buffer_write_bytes": getattr(result, "weight_buffer_write_bytes", 0),
        "energy_total_pj": {
            "low": breakdown.total.low,
            "typical": breakdown.total.typical,
            "high": breakdown.total.high,
        },
        "energy_total_j": round(breakdown.total.typical / 1e12, 6),
        "avg_power_w": round(avg_power_w, 3),
        "energy_by_component_pj": {
            k: {"low": v.low, "typical": v.typical, "high": v.high}
            for k, v in breakdown.by_component.items()
        },
        "energy_by_action_pj": {
            k: {"low": v.low, "typical": v.typical, "high": v.high}
            for k, v in breakdown.by_action.items()
        },
        "ert_source": {
            "profile": hw.energy.ert_profile,
            "citations": _ert_citations(hw, ert),
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the action-count x ERT energy model from tvsim_core.inputs JSON.",
    )
    p.add_argument("--workload", required=True, help="workload basename in tvsim_core/inputs/AIworkload_config/ or a JSON path")
    p.add_argument("--hardware", required=True, help="hardware basename in tvsim_core/inputs/hardware_config/")
    p.add_argument("--lpddr5-backend", default=None, choices=["fixed", "ramulator"], help="override LPDDR5 backend")
    p.add_argument("--hb-wmem-backend", default=None, choices=["fixed", "analytical", "hbm3_proxy"], help="override HB-WMEM backend")
    p.add_argument(
        "--no-stage-through-sram",
        dest="stage_through_sram",
        action="store_false",
        default=None,
        help="disable SRAM staging",
    )
    p.add_argument("--output", "-o", type=Path, default=None, help="write JSON result to this path (default: tvsim_core/energy/modeled/output/<workload>__<hardware>_energy.json)")
    p.add_argument("--list", action="store_true", help="list available configs and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list:
        print("hardware configs:", ", ".join(list_hardware_configs()))
        print("workload configs:", ", ".join(list_ai_workload_configs()))
        return 0

    result = evaluate_energy(
        args.workload,
        args.hardware,
        lpddr5_backend=args.lpddr5_backend,
        hb_wmem_backend=args.hb_wmem_backend,
        stage_through_sram=args.stage_through_sram,
    )
    payload = json.dumps(result, indent=2)
    out_path = args.output
    if out_path is None:
        out_dir = Path(__file__).resolve().parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Sanitize workload path for filename.
        workload_name = Path(args.workload).stem
        out_path = out_dir / f"{workload_name}__{args.hardware}_energy.json"
    out_path.write_text(payload, encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
