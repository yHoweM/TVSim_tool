"""P45 D-side SRAM organization, audited area and static-leakage accounting.

The SRAM capacity is a per-layer working set, not storage for all 32 layers.
P44 event timing and dynamic action energy are retained.  Only the old SRAM
leakage term is replaced; OpenSTA dynamic power is deliberately not added again.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import ceil
from pathlib import Path
from typing import Any

from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
KIB = 1024
BANK_KIB = 64
GDN_HEADS = 32
GQA_KV_GROUPS = 4
GDN_STATE_KIB_PER_HEAD = 64
GDN_CONV_HISTORY_KIB = 24
KV_HISTORY_DOUBLE_BUFFER_KIB = 2 * 64
KV_CURRENT_KIB = 2
KV_GROUP_KIB = KV_HISTORY_DOUBLE_BUFFER_KIB + KV_CURRENT_KIB
WEIGHT_FIFO_KIB = 32
STREAM_TILE_BUFFER_KIB = 4
SHARED_ACTIVATION_BANKS = 4
SHARED_ACTIVATION_KIB = SHARED_ACTIVATION_BANKS * BANK_KIB
P8_IDLE_SRAM_BANKS = 8 * 67

BANK_EVIDENCE = Path(
    "archive/dense_gqa_legacy_20261112/model_validation/evidence/qwen3_8b_prefill_dse/"
    "fp8_physical_bank_area_cacti7/fp8_physical_bank_area_cacti7.json"
)
DTREE_EVIDENCE = Path("model_validation/evidence/asap7/dtree64/dtree64_results.json")
DTREE_POWER_EVIDENCE = Path("model_validation/evidence/asap7/dtree64/power_result.json")
VECTOR_SFU_EVIDENCE = Path("model_validation/evidence/asap7/vector_sfu/vector_sfu_results.json")


@dataclass(frozen=True, slots=True)
class PhysicalCalibrations:
    sram_bank_area_mm2: float
    sram_bank_leakage_w: float
    dtree_area_mm2: float
    dtree_leakage_w: float
    vector_area_mm2_per_core: float
    sfu_area_mm2_per_pipeline: float
    sfu_pipelines_per_core: int
    regfile_area_mm2_per_core: float
    source_paths: dict[str, str]


def load_physical_calibrations(root: Path = ROOT) -> PhysicalCalibrations:
    bank_path = root / BANK_EVIDENCE
    if bank_path.is_file():
        bank_doc = json.loads(bank_path.read_text(encoding="utf-8"))
        bank = next(row for row in bank_doc["bank_types"] if row["bank_type_id"] == "64kib_1024b_1RW")
        bank_source = str(BANK_EVIDENCE)
    else:
        # The legacy archive is optional.  Recover the identical CACTI proxy
        # from a current P46 row instead of silently dropping physical accounting.
        bank_source = (
            "model_validation/evidence/tvsim2_qwen35/qwen35_dtree_1rw/"
            "qwen35_dtree_1rw_v1.json#results[0]"
        )
        row = json.loads((root / bank_source.split("#")[0]).read_text(encoding="utf-8"))["results"][0]
        banks = row["sram_organization"]["total_banks"]
        bank = {
            "bank_kib": BANK_KIB,
            "io_bits": 1024,
            "ports": "1RW",
            "calibrated_area_mm2_per_bank": row["area"]["breakdown_mm2"]["sram"] / banks,
            "leakage_mW_per_bank": 1e3 * row["sram_leakage_energy_j"] / (banks * row["time_s"]),
        }
    assert bank["bank_kib"] == BANK_KIB and bank["io_bits"] == 1024 and bank["ports"] == "1RW"
    dtree_doc = json.loads((root / DTREE_EVIDENCE).read_text(encoding="utf-8"))
    power_doc = json.loads((root / DTREE_POWER_EVIDENCE).read_text(encoding="utf-8"))
    vector_doc = json.loads((root / VECTOR_SFU_EVIDENCE).read_text(encoding="utf-8"))
    vector = next(row for row in vector_doc["results"] if row["operator"] == "vector")
    sfu = next(row for row in vector_doc["results"] if row["operator"] == "sfu5")
    assert dtree_doc["verification"]["latency_cycles"] == 7
    assert dtree_doc["post_synthesis_sta"]["timing_pass"]
    assert vector["post_synthesis_sta"]["timing_pass"]
    assert sfu["post_synthesis_sta"]["timing_pass"]
    return PhysicalCalibrations(
        sram_bank_area_mm2=bank["calibrated_area_mm2_per_bank"],
        sram_bank_leakage_w=bank["leakage_mW_per_bank"] * 1e-3,
        dtree_area_mm2=dtree_doc["synthesis"]["area_mm2"],
        dtree_leakage_w=power_doc["leakage_w_per_tree"],
        vector_area_mm2_per_core=vector["synthesis"]["area_mm2"],
        sfu_area_mm2_per_pipeline=sfu["synthesis"]["area_mm2"],
        sfu_pipelines_per_core=128,
        regfile_area_mm2_per_core=0.001,
        source_paths={
            "sram_bank": bank_source,
            "dtree": str(DTREE_EVIDENCE),
            "dtree_power": str(DTREE_POWER_EVIDENCE),
            "vector_sfu": str(VECTOR_SFU_EVIDENCE),
        },
    )


def dtree_sram_organization(core_count: int, batch: int = 8) -> dict[str, Any]:
    """Partition one GDN-layer and one GQA-layer working set across D cores."""
    if core_count not in {1, 2, 4, 8, 12, 16}:
        raise ValueError("D core count must be 1, 2, 4, 8, 12 or 16")
    if batch not in {1, 2, 4, 8, 16, 32}:
        raise ValueError("batch must be a power of two between 1 and 32")
    cores = []
    for core in range(core_count):
        gdn_heads = len(range(core, GDN_HEADS, core_count))
        kv_groups = len(range(core, GQA_KV_GROUPS, core_count))
        state_kib = gdn_heads * GDN_STATE_KIB_PER_HEAD
        conv_kib = GDN_CONV_HISTORY_KIB if core == 0 else 0
        kv_kib = kv_groups * KV_GROUP_KIB
        required_kib = state_kib + conv_kib + kv_kib + WEIGHT_FIFO_KIB + STREAM_TILE_BUFFER_KIB
        banks = ceil(required_kib / BANK_KIB)
        cores.append(
            {
                "core": core,
                "gdn_heads": gdn_heads,
                "gdn_state_kib": state_kib,
                "conv_history_kib": conv_kib,
                "kv_groups": kv_groups,
                "kv_buffer_kib": kv_kib,
                "weight_fifo_kib": WEIGHT_FIFO_KIB,
                "stream_tile_buffer_kib": STREAM_TILE_BUFFER_KIB,
                "private_required_kib": required_kib,
                "private_banks": banks,
                "private_capacity_kib": banks * BANK_KIB,
                "private_fragmentation_kib": banks * BANK_KIB - required_kib,
            }
        )
    # X + QKV + Z + Y require 20 KiB/batch. Grouped Decode scales the
    # provisioned 64-KiB banks without increasing the exposed transport rate.
    shared_required_kib = 20 * batch
    shared_activation_banks = SHARED_ACTIVATION_BANKS * max(1, batch // 8)
    shared_activation_kib = shared_activation_banks * BANK_KIB
    assert shared_required_kib <= shared_activation_kib
    private_banks = sum(core["private_banks"] for core in cores)
    return {
        "scope": "one GDN layer plus one GQA layer working set; persistent state/KV remain in DRAM between layers",
        "bank_contract": "64 KiB, 1024-bit, 1RW calibrated CACTI7 proxy",
        "batch": batch,
        "core_count": core_count,
        "per_core": cores,
        "private_required_kib": sum(core["private_required_kib"] for core in cores),
        "private_banks": private_banks,
        "shared_activation_required_kib": shared_required_kib,
        "shared_activation_capacity_kib": shared_activation_kib,
        "shared_activation_banks": shared_activation_banks,
        "shared_activation_raw_read_bytes_per_cycle": shared_activation_banks * 1024 // 8,
        "shared_activation_read_bytes_per_cycle": 256,
        "shared_activation_bandwidth_note": "raw striped read capability scales with banks; only 256 B/cycle is exposed to the activation path in every group-size configuration",
        "total_banks": private_banks + shared_activation_banks,
        "total_capacity_kib": (private_banks + shared_activation_banks) * BANK_KIB,
        "lifetime": "state/KV buffers are reused across batches; full-width activation is shared rather than replicated per D core",
        "limitation": "capacity/bank-striping proxy; per-bank write scheduling, address mapping and NoC topology are not closed",
    }


def audited_d_area(
    core_count: int,
    trees_per_core: int,
    batch: int = 8,
    calibrations: PhysicalCalibrations | None = None,
) -> dict[str, Any]:
    cal = calibrations or load_physical_calibrations()
    organization = dtree_sram_organization(core_count, batch)
    sram = organization["total_banks"] * cal.sram_bank_area_mm2
    dtree = core_count * trees_per_core * cal.dtree_area_mm2
    vector = core_count * cal.vector_area_mm2_per_core
    sfu = core_count * cal.sfu_pipelines_per_core * cal.sfu_area_mm2_per_pipeline
    regfile = core_count * cal.regfile_area_mm2_per_core
    return {
        "scope": "D-side audited area only; excludes P cores, NoC, DMA, PHY, controller and P&R overhead",
        "core_count": core_count,
        "trees_per_core": trees_per_core,
        "total_trees": core_count * trees_per_core,
        "sram_banks": organization["total_banks"],
        "breakdown_mm2": {
            "sram": sram,
            "dtree": dtree,
            "vector": vector,
            "sfu": sfu,
            "regfile": regfile,
        },
        "total_mm2": sram + dtree + vector + sfu + regfile,
    }


def evaluate_dtree_physical(
    case: dict[str, Any],
    calibrations: PhysicalCalibrations | None = None,
) -> dict[str, Any]:
    """Replace P44 SRAM leakage and add D-tree leakage without changing timing."""
    cal = calibrations or load_physical_calibrations()
    old = case["energy_model"]
    cores = case["core_count"]
    batch = case["batch"]
    trees = case["trees_per_core"]
    cycles = case["modeled_decode_step_cycles"]
    time_s = cycles / FREQUENCY_HZ
    organization = dtree_sram_organization(cores, batch)
    area = audited_d_area(cores, trees, batch, cal)
    dynamic = old["dynamic_energy_j"]
    sram_leakage = organization["total_banks"] * cal.sram_bank_leakage_w * time_s
    dtree_leakage = cores * trees * cal.dtree_leakage_w * time_s
    energy = dynamic + sram_leakage + dtree_leakage
    p8_idle = P8_IDLE_SRAM_BANKS * cal.sram_bank_leakage_w * time_s
    with_idle = energy + p8_idle
    return {
        "configuration": case["configuration"],
        "core_count": cores,
        "batch": batch,
        "history_tokens": case["history_tokens"],
        "trees_per_core": trees,
        "activation_model": case["activation_model"],
        "cycles": cycles,
        "time_s": time_s,
        "dynamic_energy_j": dynamic,
        "sram_leakage_energy_j": sram_leakage,
        "dtree_leakage_energy_j": dtree_leakage,
        "energy_j": energy,
        "energy_per_batch_j": energy / batch,
        "edp_j_s": energy * time_s,
        "edp_per_batch_j_s": energy * time_s / batch,
        "p8_idle_sram_leakage_energy_j": p8_idle,
        "energy_with_p8_idle_sram_leakage_j": with_idle,
        "energy_per_batch_with_p8_idle_sram_leakage_j": with_idle / batch,
        "edp_per_batch_with_p8_idle_sram_leakage_j_s": with_idle * time_s / batch,
        "average_modeled_power_w": energy / time_s,
        "p44_energy_j": old["energy_j"],
        "p44_sram_leakage_energy_j": old["sram_leakage_energy_j"],
        "energy_delta_vs_p44_j": energy - old["energy_j"],
        "sram_organization": organization,
        "area": area,
        "conservation": {
            "cycles_unchanged": cycles == old["cycles"],
            "dynamic_energy_unchanged_j": dynamic,
            "dram_total_bytes": case["dram_total_bytes"],
            "noc_leaf_bytes": case["noc_leaf_bytes"],
            "total_padded_macs": case["mac_audit"]["independent"]["total"],
        },
        "accounting": "P44 dynamic action energy + new SRAM static leakage + ASAP7 D-tree static leakage; no OpenSTA dynamic power added",
    }


def calibration_metadata(cal: PhysicalCalibrations) -> dict[str, Any]:
    result = asdict(cal)
    result["sram_bank_leakage_mw"] = result.pop("sram_bank_leakage_w") * 1e3
    result["dtree_leakage_uw"] = result.pop("dtree_leakage_w") * 1e6
    return result
