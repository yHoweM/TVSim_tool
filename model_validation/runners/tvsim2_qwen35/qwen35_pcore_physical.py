"""Audited P-core area proxy for the Qwen3.5 P-core-count DSE (P60).

The 128x128 SA area is an LLMCompass FP16-PE extrapolation, not an FP8 P&R
result.  Vector/SFU use the existing ASAP7 probes and SRAM uses the same
64-KiB/1024-bit/1RW CACTI7 proxy as the current D-side physical accounting.
NoC, DMA, PHY, controller and implementation overhead are excluded.
"""
from __future__ import annotations

from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import (
    PhysicalCalibrations,
    load_physical_calibrations,
)

P_SRAM_BANKS_PER_CORE = 67
P_SA_AREA_MM2_PER_CORE = 4 * 1.078
P_VECTOR_LANES_PER_CORE = 4
P_SFU_PIPELINES_PER_CORE = 512
P_CONTROL_RF_AREA_MM2_PER_CORE = 1.345


def audited_p_area(
    core_count: int,
    calibrations: PhysicalCalibrations | None = None,
    sa_count: int = 1,
    sram_banks_per_core: int = P_SRAM_BANKS_PER_CORE,
) -> dict[str, Any]:
    if core_count not in {1, 2, 4, 8}:
        raise ValueError("P core count must be 1, 2, 4 or 8")
    if sa_count not in {1, 2}:
        raise ValueError("SA count must be one or two in the current audited contract")
    if sram_banks_per_core < P_SRAM_BANKS_PER_CORE:
        raise ValueError("P64 capacity expansion must retain the 67-bank baseline")
    cal = calibrations or load_physical_calibrations()
    per_core = {
        "sram": sram_banks_per_core * cal.sram_bank_area_mm2,
        "sa_128x128": sa_count * P_SA_AREA_MM2_PER_CORE,
        "vector": P_VECTOR_LANES_PER_CORE * cal.vector_area_mm2_per_core,
        "sfu": P_SFU_PIPELINES_PER_CORE * cal.sfu_area_mm2_per_pipeline,
        "control_rf": P_CONTROL_RF_AREA_MM2_PER_CORE,
    }
    return {
        "scope": "P-core audited area proxy; excludes D cores, NoC, DMA, PHY, controller and P&R overhead",
        "core_count": core_count,
        "sram_banks_per_core": sram_banks_per_core,
        "sa_per_core": sa_count,
        "breakdown_mm2_per_core": per_core,
        "per_core_mm2": sum(per_core.values()),
        "total_mm2": core_count * sum(per_core.values()),
        "provenance": {
            "sa": f"{sa_count} x 4 x 1.078 mm2 LLMCompass 64x64 FP16-PE proxy; extrapolated to 128x128, not FP8 P&R",
            "vector_sfu": cal.source_paths["vector_sfu"],
            "sram": cal.source_paths["sram_bank"],
            "control_rf": "legacy 1.345 mm2/core first-order assumption; not synthesized",
        },
    }
