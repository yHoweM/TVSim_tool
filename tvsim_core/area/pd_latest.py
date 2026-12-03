"""Auditable area rollup for 16/32-core FP8/BF16 P/D designs.

SA remains an LLMCompass estimate. Vector, SFU and D-tree areas come from the
ASAP7 post-synthesis probes. P-SRAM uses the per-bank CACTI inventory. D-SRAM
provisionally uses 16 KiB/1024-bit/1RW banks; its port schedule is not closed.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P_SRAM_EVIDENCE = ROOT / "model_validation" / "evidence" / "qwen3_8b_prefill_dse" / "fp8_physical_bank_area_cacti7" / "fp8_physical_bank_area_cacti7.json"
BANK_EVIDENCE = P_SRAM_EVIDENCE
DTREE_EVIDENCE = ROOT / "model_validation" / "evidence" / "asap7" / "dtree64" / "dtree64_results.json"
VECTOR_SFU_EVIDENCE = ROOT / "model_validation" / "evidence" / "asap7" / "vector_sfu" / "vector_sfu_results.json"

CORES = 16
DIE_FIXED_MM2 = 62.23  # NoC + HB pads + MC + PCIe; legacy fixed caliber
IMPLEMENTATION_MARGIN_MM2 = 20.0  # DMA/P&R reserve assumption, not a measured block
PACKAGE_AREA_FLOOR_MM2 = 160.0
CONTROL_AREA_MM2 = 1.324
P_REGFILE_AREA_MM2 = 0.021
D_REGFILE_AREA_MM2 = 0.001
SA_AREA_MM2 = 1.078
P_VECTOR_LANES = 4
D_VECTOR_LANES = 1
P_SFU_PIPELINES = 4 * 128
D_SFU_PIPELINES = 128
D_SRAM_BANK_KIB = 16


@lru_cache(maxsize=1)
def _evidence() -> tuple[dict, dict, dict]:
    return tuple(json.loads(path.read_text(encoding="utf-8")) for path in (
        P_SRAM_EVIDENCE, DTREE_EVIDENCE, VECTOR_SFU_EVIDENCE,
    ))


@lru_cache(maxsize=None)
def _p_sram_document(evidence_path: str) -> dict:
    return json.loads(Path(evidence_path).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def p_sram_area_mm2(sp_mib: float, arrays: int,
                    evidence_path: str | Path | None = None) -> float:
    path = str(evidence_path or P_SRAM_EVIDENCE)
    p_doc = _p_sram_document(path)
    name = f"sp{sp_mib:g}_a{arrays}"
    matches = [row for row in p_doc["config_summaries"] if row["config_id"] == name]
    if len(matches) != 1:
        raise ValueError(f"No physical P-SRAM area for {name} in {path}")
    return matches[0]["calibrated_sram_area_mm2_per_core"]


@lru_cache(maxsize=1)
def asap7_unit_areas_mm2() -> dict[str, float]:
    _, dtree, vector_sfu = _evidence()
    results = {row["operator"]: row for row in vector_sfu["results"]}
    return {
        "vector_lane": results["vector"]["synthesis"]["area_mm2"],
        "sfu_pipeline": results["sfu5"]["synthesis"]["area_mm2"],
        "dtree64": dtree["synthesis"]["area_mm2"],
    }


@lru_cache(maxsize=1)
def d_sram_bank_area_mm2() -> float:
    p_doc, _, _ = _evidence()
    matches = [row for row in p_doc["bank_types"] if row["bank_type_id"] == "16kib_1024b_1RW"]
    if len(matches) != 1:
        raise ValueError("Missing provisional 16 KiB/1024-bit D-SRAM bank")
    return matches[0]["calibrated_area_mm2_per_bank"]


def core_area_breakdown_mm2(sp_mib: float, arrays: int, d_sp_kib: int, d_trees: int,
                            p_sram_evidence: str | Path | None = None) -> dict[str, float]:
    if d_sp_kib % D_SRAM_BANK_KIB:
        raise ValueError("D-SRAM capacity must be a multiple of 16 KiB")
    units = asap7_unit_areas_mm2()
    return {
        "p_sa": SA_AREA_MM2 * arrays,
        "p_vector": units["vector_lane"] * P_VECTOR_LANES,
        "p_sfu": units["sfu_pipeline"] * P_SFU_PIPELINES,
        "p_regfile": P_REGFILE_AREA_MM2,
        "p_sram_including_shared192": p_sram_area_mm2(sp_mib, arrays, p_sram_evidence),
        "d_trees": units["dtree64"] * d_trees,
        "d_vector": units["vector_lane"] * D_VECTOR_LANES,
        "d_sfu": units["sfu_pipeline"] * D_SFU_PIPELINES,
        "d_regfile": D_REGFILE_AREA_MM2,
        "d_sram_provisional": d_sram_bank_area_mm2() * (d_sp_kib // D_SRAM_BANK_KIB),
        "control": CONTROL_AREA_MM2,
    }


def die_area_mm2(sp_mib: float, arrays: int, d_sp_kib: int, d_trees: int,
                 cores: int = CORES,
                 p_sram_evidence: str | Path | None = None) -> dict:
    core = core_area_breakdown_mm2(sp_mib, arrays, d_sp_kib, d_trees, p_sram_evidence)
    core_total = sum(core.values())
    # Fixed total DRAM channels keep MC/HB/PCIe constant. Only the legacy NoC
    # term scales linearly with core count as a first-order 32-core proxy.
    fixed_area = DIE_FIXED_MM2 + 12.7 * (cores / CORES - 1)
    content = cores * core_total + fixed_area
    content_with_margin = content + IMPLEMENTATION_MARGIN_MM2
    return {
        **{f"{key}_mm2_per_core": value for key, value in core.items()},
        "cores": cores,
        "core_area_mm2": core_total,
        "fixed_area_mm2": fixed_area,
        "logic_content_mm2": content,
        "implementation_margin_mm2": IMPLEMENTATION_MARGIN_MM2,
        "die_area_mm2": content_with_margin,
        "package_area_mm2": max(PACKAGE_AREA_FLOOR_MM2, content_with_margin),
        "package_density_gibit_per_mm2": 64.0 / max(PACKAGE_AREA_FLOOR_MM2, content_with_margin),
        "package_cost_rmb": 100_000.0 * max(PACKAGE_AREA_FLOOR_MM2, content_with_margin),
    }


AREA_PROVENANCE = {
    "sa": "LLMCompass 7 nm FP16-PE proxy, 1.078 mm2 per 64x64 array",
    "vector_sfu": str(VECTOR_SFU_EVIDENCE),
    "dtree": str(DTREE_EVIDENCE),
    "p_sram": str(P_SRAM_EVIDENCE),
    "d_sram": "Provisional 16 KiB/1024-bit/1RW CACTI banks; port schedule not closed",
    "fixed": "16-core 62.23 mm2 legacy NoC/HB/MC/PCIe; NoC scales linearly at 32 cores; 20 mm2 DMA/P&R margin",
}
