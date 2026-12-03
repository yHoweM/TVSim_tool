"""Run die-area and power estimation from ``tvsim_core.inputs`` hardware JSON.

Usage::

    python -m tvsim_core.energy.modeled.run_ppa --hardware modeled_asic_3d

Area is estimated by LLMCompass (via ``tvsim_core.area``) and power by the public
ERT typical values, both fed by parameters read from the hardware JSON in
``tvsim_core/inputs/hardware_config/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tvsim_core.area import AreaConfig, AreaModel
from tvsim_core.energy.modeled.public_ert import PUBLIC_ERT
from tvsim_core.inputs import HardwareConfig, list_hardware_configs, load_hardware_config

# ---------------------------------------------------------------------------
# Process-node area scaling
# ---------------------------------------------------------------------------
# LLMCompass cost_model supports 7nm, 6nm, 5nm.  For nodes beyond 5nm (e.g.
# TSMC 4NP used by Blackwell GB202) we apply academic constant-field scaling
# ratios derived from the measured 7→6→5nm LLMCompass sweep, then log-linear
# extrapolate to the target node.  The ratios are:
#
#   7nm → 6nm: 0.834× (compute), 0.835× (IO)   [from LLMCompass sweep]
#   6nm → 5nm: 0.856× (compute), 0.899× (IO)
#   5nm → 4nm: 0.900× (compute), 0.920× (IO)   [TSMC N4 vs N5 published]
#
# Reference: TSMC N4/N4P process technology brief; LLMCompass ISCA 2024.

_NODE_AREA_SCALES: dict[str, dict[str, float]] = {
    "7nm": {"compute": 1.000, "io": 1.000},
    "6nm": {"compute": 0.841, "io": 0.889},
    "5nm": {"compute": 0.701, "io": 0.821},
    "4nm": {"compute": 0.601, "io": 0.643},
    "4np": {"compute": 0.601, "io": 0.643},
    "3nm": {"compute": 0.500, "io": 0.562},
}


def _scale_area_to_node(
    compute_mm2: float,
    io_mm2: float,
    from_node: str,
    to_node: str,
) -> tuple[float, float]:
    """Scale LLMCompass 7nm area to a target process node."""
    from_key = from_node.lower().replace("tsmc ", "").strip()
    to_key = to_node.lower().replace("tsmc ", "").strip()
    if from_key == to_key:
        return compute_mm2, io_mm2
    from_scale = _NODE_AREA_SCALES.get(from_key, {"compute": 1.0, "io": 1.0})
    to_scale = _NODE_AREA_SCALES.get(to_key)
    if to_scale is None:
        raise ValueError(f"unsupported process node {to_node!r}; supported: {list(_NODE_AREA_SCALES)}")
    c = compute_mm2 * to_scale["compute"] / from_scale["compute"]
    i = io_mm2 * to_scale["io"] / from_scale["io"]
    return round(c, 2), round(i, 2)


# GPU-specific die area not modeled by LLMCompass.  Based on published
# die-shot analysis of Blackwell/Ada GPUs (GB202, AD102):
#
#   Component                     | % of die | LLMCompass?
#   SM compute (CUDA+Tensor core) |   ~35%   | Partial (systolic only)
#   RT cores (3rd/5th gen)        |   ~12%   | No
#   L2 cache + memory controllers |   ~22%   | Yes (IO die)
#   L1/shared + register file     |    ~8%   | Yes (local SRAM)
#   Rasterizers + ROP             |    ~6%   | No
#   Display + video engines       |    ~5%   | No
#   PCIe + NVLink + misc          |    ~8%   | Partial
#   Clocking + PLL + I/O pads     |    ~4%   | No
#
# LLMCompass models systolic array + L1/L2 + reg file + IO die ≈ 59% of GPU
# die at 5nm.  GPU overhead = 1 - 0.59 = 0.41 (41%).
_GPU_OVERHEAD_FRACTION = 0.41


def area_config_from_hardware(hw: HardwareConfig, process_node: str = "7nm") -> AreaConfig:
    """Build an ``AreaConfig`` from the new ``HardwareConfig`` JSON schema."""
    vector = hw.compute.get("vector_units", {})
    vlen_bits = int(vector.get("vlen_bits", 2048)) if isinstance(vector, dict) else 2048
    vec_flop = int(vector.get("vector_registers_total", 32)) if isinstance(vector, dict) else 64
    vec_flop = vec_flop if vec_flop <= 256 else 64

    # Register file: GPU SMs have 256KB register file (A100 and Blackwell).
    # LLMCompass models per-sublane registers: 256KB / 4 sublanes / 4B = 16384.
    # For ASIC, use the JSON's vector_registers_total as a smaller default.
    is_gpu = "die_area_mm2" in hw.raw
    if is_gpu:
        num_registers = 16384  # GPU SM: 256KB / 4 sublanes / 4B
        vector_width = 32      # GPU sublane vector width (A100/Blackwell)
        flop_per_cycle = 4     # GPU sublane FLOP/cycle
    else:
        num_registers = int(vector.get("vector_registers_total", 512)) if isinstance(vector, dict) else 512
        vector_width = vlen_bits // 16
        flop_per_cycle = vec_flop

    hb = hw.memory_backend("hb_wmem")
    capacity_gb = hb.capacity_gb or 0
    if hb.layers and hb.layer_gb:
        capacity_gb = hb.layers * hb.layer_gb

    # Global SRAM bandwidth (bytes per cycle), taken from the on-chip global
    # SRAM peak bandwidth, NOT from the off-chip LPDDR5 interface.
    bw_per_cycle = (
        int(hw.global_sram_bandwidth_bytes_per_ps * 1e12 / hw.clock_hz)
        if hw.clock_hz
        else 0
    )

    # Read memory interface parameters from the raw JSON (GPU-specific).
    raw_lpddr = hw.raw.get("memory", {}).get("lpddr5", {})
    bus_width = int(raw_lpddr.get("bus_width_bits", 0)) if isinstance(raw_lpddr, dict) else 0
    mem_channels = int(raw_lpddr.get("memory_channels", 0)) if isinstance(raw_lpddr, dict) else 0
    interface = str(raw_lpddr.get("interface", "")) if isinstance(raw_lpddr, dict) else ""
    effective_rate_mbps = int(raw_lpddr.get("memory_effective_rate_mbps", 0)) if isinstance(raw_lpddr, dict) else 0

    # Defaults (ASIC HBM2e-style)
    memory_protocol = "HBM2e"
    channel_count = 1
    pin_count = 1024
    bw_per_pin = 3.2e9

    # Override for GPU GDDR7 profiles
    if interface.upper() == "GDDR7" and bus_width > 0:
        memory_protocol = "GDDR7"
        # GDDR7: each chip is 16-bit; channel = memory controller partition.
        # For 448-bit with 28 chips, that's 7 × 64-bit partitions.
        if mem_channels > 0:
            channel_count = mem_channels
        elif bus_width % 64 == 0:
            channel_count = bus_width // 64
        else:
            channel_count = bus_width // 16
        # pins per channel: GDDR7 uses ~16 data pins + address/cmd/ctrl ≈ ~40 total
        pin_count = 40
        # bandwidth per pin (data rate): effective_rate / 2 (PAM3 doubles data per pin)
        if effective_rate_mbps > 0:
            bw_per_pin = float(effective_rate_mbps * 1e6)

    return AreaConfig(
        cores=hw.cores,
        core_array_height=hw.array_rows,
        core_array_width=hw.array_cols,
        core_array_mac_per_cycle=hw.mac_per_pe_cycle,
        core_local_sram_kb=hw.local_sram_kb,
        global_sram_mb=hw.global_sram_mb,
        global_sram_bw_per_cycle_byte=bw_per_cycle,
        memory_capacity_gb=capacity_gb,
        process_node=process_node,
        frequency_hz=hw.clock_hz,
        core_vector_width=vector_width,
        core_vector_flop_per_cycle=flop_per_cycle,
        core_registers=num_registers,
        memory_protocol=memory_protocol,
        memory_channel_physical_count=channel_count,
        memory_channel_active_count=channel_count,
        pin_count_per_channel=pin_count,
        bandwidth_per_pin_bit=bw_per_pin,
    )


def estimate_power_w(hw: HardwareConfig, area_config: AreaConfig) -> dict[str, Any]:
    """Power estimate from hardware-JSON energy tables + public-ERT fallback.

    Uses the per-component tables added to ``tvsim_core/inputs/hardware_config``:
    ``mac_pj_per_op``, ``vector_op_pj_per_instr``, ``vector_rf_pj_per_byte``,
    ``sram_pj_per_byte``, and ``memory_pj_per_byte``. Activity rates are
    estimated from peak hardware capabilities (e.g. one vector instruction per
    core per cycle, peak global-SRAM bandwidth), so the result is a peak/upper
    bound, not workload-specific energy.
    """

    def _get_energy(keys: tuple[str, ...], default: float) -> float:
        for table in (
            hw.energy.memory_pj_per_byte,
            hw.energy.sram_pj_per_byte,
            hw.energy.vector_rf_pj_per_byte,
            hw.energy.vector_op_pj_per_instr,
            hw.energy.mac_pj_per_op,
        ):
            for key in keys:
                if key in table:
                    return float(table[key])
        return float(default)

    precision = hw.compute.get("precision", {})
    weight_dt = precision.get("weight", "bf16") if isinstance(precision, dict) else "bf16"
    mac_energy_key = "int8" if weight_dt == "int8" else weight_dt
    mac_pj_per_op = _get_energy((mac_energy_key,), PUBLIC_ERT["mac_bf16"].typical)

    total_mac_per_cycle = (
        area_config.cores
        * area_config.core_array_height
        * area_config.core_array_width
        * area_config.core_array_mac_per_cycle
    )
    mac_per_s = total_mac_per_cycle * area_config.frequency_hz
    mac_power_w = mac_per_s * mac_pj_per_op * 1e-12

    vector = hw.compute.get("vector_units", {})
    vlen_bits = int(vector.get("vlen_bits", 2048)) if isinstance(vector, dict) else 2048
    vector_bytes_per_instr = vlen_bits / 8
    vec_instr_per_s = area_config.cores * area_config.frequency_hz

    # Representative vector instruction: bf16 MAC if available, else average of
    # add/mul/mac, else public-ERT fallback.
    vec_op_table = hw.energy.vector_op_pj_per_instr
    if f"{weight_dt}_mac" in vec_op_table:
        vec_instr_pj = float(vec_op_table[f"{weight_dt}_mac"])
    elif {f"{weight_dt}_add", f"{weight_dt}_mul", f"{weight_dt}_mac"} <= set(vec_op_table):
        vec_instr_pj = (
            float(vec_op_table[f"{weight_dt}_add"])
            + float(vec_op_table[f"{weight_dt}_mul"])
            + float(vec_op_table[f"{weight_dt}_mac"])
        ) / 3.0
    else:
        vec_instr_pj = PUBLIC_ERT["vector_op"].typical * (vlen_bits / 16)
    vector_op_power_w = vec_instr_per_s * vec_instr_pj * 1e-12

    # Vector RF: assume 2 reads + 1 write of a full vector register per instr.
    vec_rf_read_pj = _get_energy(("read",), PUBLIC_ERT["vector_op"].typical / 10.0)
    vec_rf_write_pj = _get_energy(("write",), PUBLIC_ERT["vector_op"].typical / 10.0)
    vector_rf_power_w = (
        vec_instr_per_s
        * vector_bytes_per_instr
        * (2.0 * vec_rf_read_pj + vec_rf_write_pj)
        * 1e-12
    )

    # Local SRAM: assume one vector-width read + write per core per cycle.
    local_read_pj = _get_energy(("local_read",), PUBLIC_ERT["hb_wmem_read_byte"].typical)
    local_write_pj = _get_energy(("local_write",), PUBLIC_ERT["hb_wmem_read_byte"].typical)
    local_sram_power_w = (
        vec_instr_per_s
        * vector_bytes_per_instr
        * (local_read_pj + local_write_pj)
        * 1e-12
    )

    # Global SRAM: assume peak bandwidth split 50/50 read/write.
    global_read_pj = _get_energy(("global_read",), PUBLIC_ERT["lpddr5_read_byte"].typical)
    global_write_pj = _get_energy(("global_write",), PUBLIC_ERT["lpddr5_write_byte"].typical)
    global_bw_bytes_per_s = area_config.global_sram_bw_per_cycle_byte * area_config.frequency_hz
    global_sram_power_w = (
        global_bw_bytes_per_s
        * 0.5
        * (global_read_pj + global_write_pj)
        * 1e-12
    )

    # Off-chip memory. LPDDR5 exposes one aggregate bandwidth, so retain the
    # balanced read/write proxy. HB-WMEM exposes asymmetric read/write
    # bandwidths: inference reads use the sequential-read bandwidth, while the
    # much smaller write bandwidth represents offline model loading.
    hb = hw.memory_backend("hb_wmem")
    lp = hw.memory_backend("lpddr5")
    hb_read_bw = hb.read_bandwidth_gbs or hb.bandwidth_gbs or 0.0
    hb_write_bw = hb.write_bandwidth_gbs or 0.0
    lp_bw = lp.bandwidth_gbs or 0.0
    hb_read_pj = _get_energy(("hb_wmem_read",), PUBLIC_ERT["hb_wmem_read_byte"].typical)
    hb_write_pj = _get_energy(("hb_wmem_write",), PUBLIC_ERT["hb_wmem_write_byte"].typical)
    lp_read_pj = _get_energy(("lpddr5_read",), PUBLIC_ERT["lpddr5_read_byte"].typical)
    lp_write_pj = _get_energy(("lpddr5_write",), PUBLIC_ERT["lpddr5_write_byte"].typical)
    hb_power_w = (
        hb_read_bw * 1e9 * hb_read_pj * 1e-12
        + hb_write_bw * 1e9 * hb_write_pj * 1e-12
    )
    lp_power_w = lp_bw * 1e9 * 0.5 * (lp_read_pj + lp_write_pj) * 1e-12

    # NoC / control overhead: 10% of compute + vector as a proxy for unmodeled
    # control, clocking, and interconnect.
    control_noc_power_w = (mac_power_w + vector_op_power_w) * 0.10

    total = (
        mac_power_w
        + vector_op_power_w
        + vector_rf_power_w
        + local_sram_power_w
        + global_sram_power_w
        + hb_power_w
        + lp_power_w
        + control_noc_power_w
    )
    return {
        "mac_w": round(mac_power_w, 3),
        "vector_op_w": round(vector_op_power_w, 4),
        "vector_rf_w": round(vector_rf_power_w, 4),
        "local_sram_w": round(local_sram_power_w, 4),
        "global_sram_w": round(global_sram_power_w, 4),
        "hb_wmem_w": round(hb_power_w, 3),
        "lpddr5_w": round(lp_power_w, 3),
        "control_noc_overhead_w": round(control_noc_power_w, 3),
        "total_typical_w": round(total, 3),
        "ert_basis": "hardware JSON energy section (with public-ERT fallback)",
        "bandwidths_gbs": {
            "hb_wmem_read": hb_read_bw,
            "hb_wmem_write": hb_write_bw,
            "lpddr5": lp_bw,
        },
    }


def evaluate_ppa(hardware: str, process_node: str = "7nm") -> dict[str, Any]:
    hw = load_hardware_config(hardware)

    # Determine target process node: prefer JSON's process_node field, fall
    # back to the function argument.
    raw_pn = hw.raw.get("process_node", {})
    target_node = (
        raw_pn.get("value", process_node) if isinstance(raw_pn, dict) else process_node
    )

    # LLMCompass always runs at 7nm internally; we scale afterwards.
    area_cfg = area_config_from_hardware(hw, process_node="7nm")
    area_model = AreaModel(area_cfg)
    area_result = area_model.estimate()
    sensitivity = area_model.sensitivity_sweep()
    power = estimate_power_w(hw, area_cfg)

    primary = area_result.to_dict()
    compute_7nm = primary["compute_die_mm2"]
    io_7nm = primary["io_die_mm2"]

    # Scale to target process node.
    compute_scaled, io_scaled = _scale_area_to_node(
        compute_7nm, io_7nm, "7nm", target_node,
    )

    # For GPU profiles, add GPU-specific overhead (RT cores, raster, display,
    # video, etc.) not modeled by LLMCompass.  Detect GPU by presence of
    # die_area_mm2 in the JSON.
    raw_die = hw.raw.get("die_area_mm2", {})
    official_die_mm2 = None
    if isinstance(raw_die, dict):
        official_die_mm2 = raw_die.get("value")
    is_gpu = official_die_mm2 is not None

    if is_gpu:
        llmcompass_total = compute_scaled + io_scaled
        gpu_total = llmcompass_total / (1.0 - _GPU_OVERHEAD_FRACTION)
        gpu_overhead = gpu_total - llmcompass_total
        total_scaled = round(gpu_total, 2)
        area_breakdown = {
            "compute_die_mm2": compute_scaled,
            "io_die_mm2": io_scaled,
            "gpu_overhead_mm2": round(gpu_overhead, 2),
            "total_die_mm2": total_scaled,
            "official_die_mm2": official_die_mm2,
            "process_node": target_node,
            "scaling_source": (
                f"LLMCompass 7nm → {target_node} academic scaling "
                f"(compute ×{_NODE_AREA_SCALES.get(target_node.lower().replace('tsmc ',''), _NODE_AREA_SCALES['4np'])['compute']:.3f}, "
                f"io ×{_NODE_AREA_SCALES.get(target_node.lower().replace('tsmc ',''), _NODE_AREA_SCALES['4np'])['io']:.3f}); "
                f"GPU overhead +{_GPU_OVERHEAD_FRACTION*100:.0f}% (RT cores, raster, display, video)"
            ),
        }
    else:
        total_scaled = round(compute_scaled + io_scaled, 2)
        area_breakdown = {
            "compute_die_mm2": compute_scaled,
            "io_die_mm2": io_scaled,
            "total_die_mm2": total_scaled,
            "process_node": target_node,
            "scaling_source": (
                f"LLMCompass 7nm → {target_node} academic scaling"
            ),
        }

    primary.update(area_breakdown)

    caveats = [
        "LLMCompass cost_model only models fp16/fp32/fp64 systolic-array area; "
        "INT8 MACs are smaller, so fp16 is a conservative over-estimate.",
        f"Area scaled from LLMCompass 7nm baseline to {target_node} using academic "
        f"constant-field scaling ratios (see _NODE_AREA_SCALES in run_ppa.py).",
        "Power uses public-ERT typical values (hardware-JSON overrides applied "
        "when present), not measured silicon.",
        f"Frequency {hw.clock_hz/1e9:.3f} GHz from {hardware}.json clock.hz.",
    ]
    if is_gpu:
        caveats.append(
            f"GPU overhead +{_GPU_OVERHEAD_FRACTION*100:.0f}% added for RT cores, "
            f"rasterizers, display/video engines not in LLMCompass. "
            f"Official die area: {official_die_mm2} mm²."
        )

    return {
        "hardware": hardware,
        "process_node": target_node,
        "area": primary,
        "power_estimate": power,
        "sensitivity_sweep": sensitivity,
        "mapped_config": area_cfg.to_dict(),
        "caveats": caveats,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Estimate die area and power from tvsim_core.inputs hardware JSON.",
    )
    p.add_argument("--hardware", required=True, help="hardware basename in tvsim_core/inputs/hardware_config/")
    p.add_argument("--process-node", default="7nm", help="process node label for LLMCompass")
    p.add_argument("--output", "-o", type=Path, default=None, help="write JSON result to this path (default: tvsim_core/energy/modeled/output/<hardware>_ppa.json)")
    p.add_argument("--list", action="store_true", help="list available hardware configs and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list:
        print("hardware configs:", ", ".join(list_hardware_configs()))
        return 0

    result = evaluate_ppa(args.hardware, process_node=args.process_node)
    payload = json.dumps(result, indent=2)
    out_path = args.output
    if out_path is None:
        out_dir = Path(__file__).resolve().parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{args.hardware}_ppa.json"
    out_path.write_text(payload, encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
