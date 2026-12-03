"""Analytical 1D steady-state RC thermal model for the 3D-DRAM stack (P3').

Closes the thermal feedback loop sketched in ``tvsim_core/memory/dram3d.py``:
per-die average powers (from an ``LLMDispatchResult`` plus the hardware
energy table) are mapped through a vertical resistance chain to steady-state
node temperatures, and temperatures are mapped back to per-die timing
derating factors (``tier_scale``) and refresh grades that the tiered
Ramulator backend already accepts.

Physical structure (cold -> hot):

    coolant (cold plate, HTC) -> TIM -> logic die -> HB -> DRAM die0
        -> HB -> die1 -> HB -> die2 -> HB -> die3 (top, adiabatic)

Every layer is a 1D vertical resistor ``R = t / (k * A)`` on the shared
stack footprint; the cold-plate convective resistor is ``1 / (HTC * A)``.
At steady state the heat crossing the segment above node ``j`` equals the
sum of all powers injected at nodes ``>= j``, so node temperatures are
cumulative sums (see ``steady_state_temperatures``).

Limitations (first-order paper model, not a HotSpot replacement):

- 1D vertical conduction only; lateral heat spreading within a die is
  ignored, so hot-spot *gradients inside* a die are invisible here.
- Steady state: no thermal capacitance, no transient/warm-up behaviour.
- Per-die power is treated as uniform over the die footprint.
- Top surface is adiabatic (all heat exits through the cold plate).
- The temperature -> tier_scale mapping is an ASSUMPTION anchored to two
  literature points (Stratum's 1.6x end-to-end tier latency difference and
  Tasa's 32ms/4ms refresh grades); it is not a measured derating curve.
  Cross-validation against HotSpot 7.0 is planned follow-up work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tvsim_core.memory.dram3d import DRAM3D_TRANSACTION_BYTES

if TYPE_CHECKING:
    from tvsim_core.dispatch.llm_dispatcher import LLMDispatchResult
    from tvsim_core.inputs import EnergyConfig

# Temperature thresholds (literature: ATLAS MICRO'26 and Tasa ICCAD'25 use
# the same 85 C retention/DVFS threshold; Tasa refresh grades 32ms/4ms at
# 85/115 C).
TIER_THRESHOLD_C = 85.0
TIER_MAX_C = 115.0
REFRESH_MS_COOL = 32.0
REFRESH_MS_HOT = 4.0
# Stratum (MICRO'25): end-to-end tier latency differs by 1.6x across the
# 8-tier stack (tRCD 1.11 -> 22.88 ns); used as the max thermal derating.
TIER_SCALE_MAX = 1.6

DRAM_ENERGY_CONSERVATION_TOL = 0.001  # 0.1 %


@dataclass(frozen=True)
class ThermalRCConfig:
    """Geometry/material parameters of the 1D vertical RC chain.

    Provenance tags (per project discipline: literature / assumption /
    design_point; nothing invented):
    """

    # literature: Tasa (ICCAD'25) DRAM die footprint; the logic die uses the
    # same area (full face-to-face hybrid bonding) -- synthetic_assumption.
    stack_area_mm2: float = 480.0
    # assumption: cold-plate coolant temperature (ATLAS reports liquid
    # cooling but no inlet temperature; 45 C is a typical datacenter
    # warm-water design point).
    coolant_temp_c: float = 45.0
    # literature: ATLAS copper liquid cold plate, 10000 W/(m^2 K).
    htc_w_per_m2k: float = 10000.0
    # assumption: thermal interface material between cold plate and logic
    # die (typical polymer TIM order of magnitude).
    tim_k_w_per_mk: float = 4.0
    tim_thickness_um: float = 20.0
    # assumption: standard full-thickness 7nm wafer, no backside thinning
    # on the logic die.  Silicon k = 148 W/(m K) is the literature value
    # near room temperature.
    logic_si_thickness_um: float = 775.0
    logic_si_k_w_per_mk: float = 148.0
    # literature: thinned stacked DRAM die, order of Tasa Table II.
    dram_die_thickness_um: float = 50.0
    dram_si_k_w_per_mk: float = 148.0
    # assumption: effective inter-die hybrid-bonding interface resistance
    # for 3 um-pitch high-density Cu-Cu pillars (110k IO/mm^2, VLSI'23
    # measurements cited by ATLAS/Tasa); lumped R, not a per-pillar value.
    hb_interface_r_k_per_w: float = 1e-3
    num_dram_dies: int = 4

    @property
    def stack_area_m2(self) -> float:
        return self.stack_area_mm2 * 1e-6

    def segment_resistances(self) -> list[float]:
        """Resistor of each chain segment, cold -> hot (K/W).

        Segment 0 sits between the coolant and the logic-die node (cold
        plate + TIM + full logic-die silicon); each later segment ``i``
        sits between die ``i-2`` and die ``i-1`` (one HB interface plus the
        full thickness of die ``i-1``).
        """
        a = self.stack_area_m2
        r_coldplate = 1.0 / (self.htc_w_per_m2k * a)
        r_tim = (self.tim_thickness_um * 1e-6) / (self.tim_k_w_per_mk * a)
        r_logic = (self.logic_si_thickness_um * 1e-6) / (
            self.logic_si_k_w_per_mk * a
        )
        r_dram = (self.dram_die_thickness_um * 1e-6) / (
            self.dram_si_k_w_per_mk * a
        )
        segments = [r_coldplate + r_tim + r_logic]
        segments.extend(
            self.hb_interface_r_k_per_w + r_dram
            for _ in range(self.num_dram_dies)
        )
        return segments

    def provenance(self) -> dict[str, dict[str, Any]]:
        """Traceable provenance table for evidence JSON."""
        return {
            "stack_area_mm2": {
                "value": self.stack_area_mm2,
                "status": "literature_plus_synthetic_assumption",
                "derivation": (
                    "Tasa (ICCAD'25) DRAM die area; logic die assumed same "
                    "footprint (full face-to-face hybrid bonding)."
                ),
            },
            "coolant_temp_c": {
                "value": self.coolant_temp_c,
                "status": "assumption",
                "derivation": "Warm-water datacenter cooling design point.",
            },
            "htc_w_per_m2k": {
                "value": self.htc_w_per_m2k,
                "status": "literature",
                "derivation": "ATLAS (MICRO'26) copper liquid cold plate.",
            },
            "tim": {
                "k_w_per_mk": self.tim_k_w_per_mk,
                "thickness_um": self.tim_thickness_um,
                "status": "assumption",
                "derivation": "Typical polymer TIM order of magnitude.",
            },
            "logic_die": {
                "thickness_um": self.logic_si_thickness_um,
                "k_w_per_mk": self.logic_si_k_w_per_mk,
                "status": "assumption",
                "derivation": (
                    "Standard full-thickness wafer; Si k=148 W/(m K) "
                    "literature value."
                ),
            },
            "dram_die": {
                "thickness_um": self.dram_die_thickness_um,
                "k_w_per_mk": self.dram_si_k_w_per_mk,
                "status": "literature",
                "derivation": "Thinned stack die, order of Tasa Table II.",
            },
            "hb_interface_r_k_per_w": {
                "value": self.hb_interface_r_k_per_w,
                "status": "assumption",
                "derivation": (
                    "Lumped interface R for 3 um-pitch Cu-Cu hybrid bonding."
                ),
            },
            "tier_scale_mapping": {
                "threshold_c": TIER_THRESHOLD_C,
                "max_c": TIER_MAX_C,
                "scale_max": TIER_SCALE_MAX,
                "status": "assumption_with_literature_anchors",
                "derivation": (
                    "Linear 1.0 -> 1.6 between 85 and 115 C, anchored to "
                    "Stratum's 1.6x end-to-end tier latency difference and "
                    "Tasa's 32ms/4ms refresh grades; NOT a measured curve."
                ),
            },
        }


@dataclass(frozen=True)
class ThermalState:
    """Steady-state node temperatures of the stack."""

    coolant_c: float
    logic_c: float
    dram_die_c: tuple[float, ...]
    logic_power_w: float
    dram_powers_w: tuple[float, ...]
    segment_resistances_k_per_w: tuple[float, ...]

    @property
    def all_nodes_c(self) -> dict[str, float]:
        nodes = {"logic": self.logic_c}
        nodes.update(
            {f"die{i}": t for i, t in enumerate(self.dram_die_c)}
        )
        return nodes


def steady_state_temperatures(
    config: ThermalRCConfig,
    logic_power_w: float,
    dram_powers_w: list[float] | tuple[float, ...],
) -> ThermalState:
    """Solve the 1D vertical RC chain (top adiabatic, coolant isothermal).

    With power injected at each node and all heat leaving through the cold
    plate, the heat crossing the segment above node ``j`` is the sum of the
    powers of nodes ``>= j``::

        T_logic = T_cool + R0 * (P_logic + P0 + ... + Pn)
        T_die_i = T_die_{i-1} + R_{i+1} * (P_i + ... + Pn)

    Powers must be non-negative; lengths must match ``num_dram_dies``.
    """
    dram_powers = tuple(float(p) for p in dram_powers_w)
    if len(dram_powers) != config.num_dram_dies:
        raise ValueError(
            f"dram_powers has {len(dram_powers)} entries, "
            f"config expects {config.num_dram_dies} dies"
        )
    if logic_power_w < 0 or any(p < 0 for p in dram_powers):
        raise ValueError("powers must be non-negative")

    segments = config.segment_resistances()
    temperatures: list[float] = []
    node_temp = config.coolant_temp_c
    # Node 0 is the logic die; nodes 1..n are DRAM dies 0..n-1.
    node_powers = (float(logic_power_w),) + dram_powers
    for index, resistance in enumerate(segments):
        downstream_power = sum(node_powers[index:])
        node_temp = node_temp + resistance * downstream_power
        temperatures.append(node_temp)
    return ThermalState(
        coolant_c=config.coolant_temp_c,
        logic_c=temperatures[0],
        dram_die_c=tuple(temperatures[1:]),
        logic_power_w=float(logic_power_w),
        dram_powers_w=dram_powers,
        segment_resistances_k_per_w=tuple(segments),
    )


@dataclass(frozen=True)
class TierDerating:
    """Temperature -> timing derating + refresh grade for one DRAM die."""

    temperature_c: float
    tier_scale: float
    refresh_ms: float
    over_limit: bool  # True above TIER_MAX_C (scale clamped, still failing)


def tier_scale_from_temperature(temperature_c: float) -> TierDerating:
    """Map a steady-state die temperature to a timing derating factor.

    ASSUMPTION with literature anchors (not a measured curve):

    - T <= 85 C: scale 1.0, refresh 32 ms (Tasa cool grade);
    - 85 < T <= 115 C: scale linear 1.0 -> 1.6, refresh 4 ms (Tasa hot
      grade; the 1.6 endpoint matches Stratum's 1.6x end-to-end tier
      latency difference);
    - T > 115 C: scale clamped at 1.6, refresh 4 ms, ``over_limit`` set —
      the die is outside the modeled operating envelope.
    """
    t = float(temperature_c)
    if t <= TIER_THRESHOLD_C:
        return TierDerating(t, 1.0, REFRESH_MS_COOL, False)
    if t <= TIER_MAX_C:
        frac = (t - TIER_THRESHOLD_C) / (TIER_MAX_C - TIER_THRESHOLD_C)
        scale = 1.0 + (TIER_SCALE_MAX - 1.0) * frac
        return TierDerating(t, scale, REFRESH_MS_HOT, False)
    return TierDerating(t, TIER_SCALE_MAX, REFRESH_MS_HOT, True)


# ---------------------------------------------------------------------------
# Power helpers: LLMDispatchResult + energy table -> average powers
# ---------------------------------------------------------------------------


def logic_die_energy_j(
    result: "LLMDispatchResult",
    energy: "EnergyConfig",
    gemm_dtype: str = "fp8",
) -> dict[str, float]:
    """Logic-die dynamic energy of one dispatched layer (joules, by part).

    Components (all from the hardware energy table):
    - GEMM MACs x ``mac_pj_per_op[gemm_dtype]`` (bf16 = 0.32 pJ under the
      W16A16 contract, fp8 = 0.077 pJ before it).  On PD-separated runs the
      record carries ``gemm_macs_by_engine``: P-routed MACs use
      ``mac_pj_per_op`` and D-routed MACs use ``d_engine_mac_pj_per_op``
      (MAC-tree caliber); homogeneous records (no engine split) behave
      exactly as before;
    - vector instructions x ``vector_op_pj_per_instr`` — the result record
      does not break instructions down by operation, so the VSOFTMAX entry
      (largest in the table) is used as a CONSERVATIVE upper bound
      (assumption; vector energy is <0.1% of the total in practice);
    - GLOBAL_SRAM / CORE_SCRATCHPAD (PD path, stage P-C') read/write bytes
      x ``sram_pj_per_byte`` (LOCAL_SRAM traffic is not tracked by
      ``LLMDispatchResult`` — known limitation);
    - vector register-file bytes x ``vector_rf_pj_per_byte``; RF bytes are
      not tracked either, so 2 reads + 1 write of 1 byte per vector element
      is ASSUMED (element-wise dataflow; the bf16 switch changes this share
      by far less than its already negligible <0.1% of the total).
    """
    parts: dict[str, float] = {}
    mac_pj = float(energy.mac_pj_per_op.get(gemm_dtype, 0.0))
    by_engine = getattr(result, "gemm_macs_by_engine", None) or {}
    if by_engine:
        p_macs = by_engine.get("P", 0)
        d_macs = by_engine.get("D", 0)
        d_pj = float(
            energy.d_engine_mac_pj_per_op.get(gemm_dtype, mac_pj)
        )
        parts["mac"] = p_macs * mac_pj * 1e-12
        parts["mac_d_engine"] = d_macs * d_pj * 1e-12
    else:
        parts["mac"] = result.gemm_macs * mac_pj * 1e-12
    vector_pj = float(energy.vector_op_pj_per_instr.get("vsoftmax", 0.0))
    parts["vector"] = result.executed_vector_instructions * vector_pj * 1e-12
    sram = result.memory_bytes_by_space.get("GLOBAL_SRAM", {})
    parts["sram_global"] = (
        sram.get("read", 0) * float(energy.sram_pj_per_byte.get("global_read", 0.0))
        + sram.get("write", 0) * float(energy.sram_pj_per_byte.get("global_write", 0.0))
    ) * 1e-12
    sp = result.memory_bytes_by_space.get("CORE_SCRATCHPAD", {})
    if sp:
        parts["core_scratchpad"] = (
            sp.get("read", 0) * float(energy.sram_pj_per_byte.get("p_scratchpad_read", 0.0))
            + sp.get("write", 0) * float(energy.sram_pj_per_byte.get("p_scratchpad_write", 0.0))
        ) * 1e-12
    # Stage P-F: on-chip NoC + PD-link transfer energy (PD path only).
    noc_bytes = sum(
        result.memory_bytes_by_space.get(space, {}).get("read", 0)
        for space in ("NOC", "PD_LINK")
    )
    if noc_bytes:
        parts["noc"] = (
            noc_bytes * float(energy.noc_pj_per_byte)
        ) * 1e-12
    rf_read = 2 * result.vector_elements
    rf_write = result.vector_elements
    parts["vector_rf"] = (
        rf_read * float(energy.vector_rf_pj_per_byte.get("read", 0.0))
        + rf_write * float(energy.vector_rf_pj_per_byte.get("write", 0.0))
    ) * 1e-12
    parts["total"] = sum(parts.values())
    return parts


def logic_die_power_w(
    result: "LLMDispatchResult",
    energy: "EnergyConfig",
    gemm_dtype: str = "fp8",
) -> float:
    """Average logic-die power: dynamic energy / layer makespan.

    Interpreting one layer's energy over its own makespan as sustained
    power assumes layers execute back-to-back at the same duty cycle —
    a first-order serving-steady-state approximation.
    """
    if result.makespan_ps <= 0:
        raise ValueError("makespan must be positive")
    return (
        logic_die_energy_j(result, energy, gemm_dtype)["total"]
        / (result.makespan_ps * 1e-12)
    )


def dram_die_powers_w(
    per_die_command_stats: dict[str, dict[str, int]],
    makespan_ps: int,
    read_energy_pj_per_byte: float,
    write_energy_pj_per_byte: float,
    num_dies: int,
) -> dict[str, Any]:
    """Per-die average DRAM power from Ramulator request counts.

    ``per_die_command_stats`` maps ``die{i}`` -> the ``command_stats`` dict
    of that die's Ramulator backend (AFTER ``collect_command_stats()``).
    Each request is one ``DRAM3D_TRANSACTION_BYTES`` (2048 B) transaction.
    Returns per-die powers (W) and the counted byte totals used by the
    energy-conservation check.
    """
    if makespan_ps <= 0:
        raise ValueError("makespan must be positive")
    powers: list[float] = []
    read_bytes: list[int] = []
    write_bytes: list[int] = []
    for die in range(num_dies):
        stats = per_die_command_stats.get(f"die{die}", {})
        r_bytes = int(stats.get("num_read_reqs", 0)) * DRAM3D_TRANSACTION_BYTES
        w_bytes = int(stats.get("num_write_reqs", 0)) * DRAM3D_TRANSACTION_BYTES
        energy_j = (
            r_bytes * read_energy_pj_per_byte + w_bytes * write_energy_pj_per_byte
        ) * 1e-12
        powers.append(energy_j / (makespan_ps * 1e-12))
        read_bytes.append(r_bytes)
        write_bytes.append(w_bytes)
    return {
        "powers_w": powers,
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "total_bytes": sum(read_bytes) + sum(write_bytes),
    }


@dataclass(frozen=True)
class EnergyConservationReport:
    counted_bytes: int
    expected_bytes: int
    rel_error: float
    tolerance: float
    passed: bool


def check_dram_energy_conservation(
    counted_bytes: int,
    expected_bytes: int,
    tolerance: float = DRAM_ENERGY_CONSERVATION_TOL,
) -> EnergyConservationReport:
    """Verify Ramulator-counted bytes match dispatcher-counted bytes.

    Per-die (reads+writes) x 2048 B must equal the ``LLMDispatchResult``
    3D-DRAM read+write byte total within ``tolerance`` (DMA splits pad
    sub-transaction requests up to one full 2048 B transaction, so a small
    positive bias is expected).
    """
    if expected_bytes <= 0:
        raise ValueError("expected_bytes must be positive")
    rel_error = abs(counted_bytes - expected_bytes) / expected_bytes
    return EnergyConservationReport(
        counted_bytes=counted_bytes,
        expected_bytes=expected_bytes,
        rel_error=rel_error,
        tolerance=tolerance,
        passed=rel_error <= tolerance,
    )
