"""P65: Qwen3.5-9B P4/SA1 and D4/D8 SRAM capacity-residency DSE."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.dtree_global_partition import schedule_dtree_partition
from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_energy import (
    decode_compute_actions_per_core,
    decode_local_sram_traffic_per_core,
    evaluate_decode_energy,
)
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    build_qwen35_decode_graph,
    decode_macs_per_core,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_pcore_physical import audited_p_area
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import (
    compute_actions_per_core,
    evaluate_prefill_energy,
    local_sram_traffic_per_core,
    sensitivity_configs,
)
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_graph import build_qwen35_prefill_graph
from model_validation.runners.tvsim2_qwen35.qwen35_sram_capacity import (
    P_BASELINE_BANKS,
    P_FULL_X_BANKS,
    apply_d_state_residency,
    apply_p_x_residency,
    audited_d_capacity_area,
    d_state_cache_organization,
    evaluate_d_capacity_energy,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract as decode_traffic_contract

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_sram_capacity_dse/qwen35_sram_capacity_dse_v1.json"
ANCHORS = OUTPUT.parent / "anchors"
P64_DECODE = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_weight_bank_dse/anchors/decode_p4_sa1_wb1.json"
P_CAPACITIES = (67, 80, 96, 112, 122, 123, 128)
D_CACHED_LAYERS = (0, 1, 6, 12, 18, 24)
D_CANDIDATES = (4, 8)
KIB = 1024
HISTORY = 1024
BATCH = 8
TREES_PER_CORE = 16


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _event(graph: list[dict[str, Any]], cores: int, partitioned: bool) -> dict[str, Any]:
    if partitioned:
        return schedule_dtree_partition(
            graph,
            core_count=cores,
            dram_bytes_per_cycle=128,
            activation_bytes_per_cycle=256,
            leaf_fifo_kib=32,
            port_model="1r1w",
        )
    return schedule_global_gdn(
        graph,
        core_count=cores,
        delivery="broadcast",
        dram_bytes_per_cycle=128,
        leaf_fifo_kib=32,
        port_model="1r1w",
        dram_arbitration="round_robin",
        sa_count=1,
    )


def _p_prefill_anchor(
    resident: bool,
    graph: list[dict[str, Any]],
    nominal,
    calibrations,
) -> dict[str, Any]:
    name = "prefill_p4_full_x" if resident else "prefill_p4_baseline"
    path = ANCHORS / f"{name}.json"
    if path.is_file():
        print(f"loaded {path}", flush=True)
        return _load(path)
    banks = P_FULL_X_BANKS if resident else P_BASELINE_BANKS
    transformed, policy = apply_p_x_residency(graph, banks)
    assert policy["full_x_resident"] is resident
    event = _event(transformed, 4, partitioned=False)
    case = {
        "configuration": name,
        "core_count": 4,
        "physical_capacity": {"banks": banks, "capacity_kib": banks * 64},
        **event,
        "modeled_first_token_cycles": event["makespan_cycles_per_gdn_layer"],
    }
    energy = evaluate_prefill_energy(
        case,
        compute_actions_per_core(transformed),
        local_sram_traffic_per_core(transformed),
        nominal,
    )
    row = {
        "configuration": name,
        "event": event,
        "energy": energy,
        "area": audited_p_area(4, calibrations, 1, banks),
        "capacity_policy": policy,
        "source": "new P65 operation-level event replay",
    }
    _write(path, row)
    print(f"{name}: cycles={event['makespan_cycles_per_gdn_layer']}", flush=True)
    return row


def _p_prefill_rows(graph, nominal, calibrations) -> list[dict[str, Any]]:
    anchors = {
        resident: _p_prefill_anchor(resident, graph, nominal, calibrations)
        for resident in (False, True)
    }
    rows = []
    for banks in P_CAPACITIES:
        resident = banks >= P_FULL_X_BANKS
        anchor = anchors[resident]
        _, policy = apply_p_x_residency(graph, banks)
        energy = evaluate_prefill_energy(
            {
                "configuration": f"p4_sa1_sram{banks}_prefill",
                "core_count": 4,
                "physical_capacity": {"banks": banks, "capacity_kib": banks * 64},
                **anchor["event"],
                "modeled_first_token_cycles": anchor["event"]["makespan_cycles_per_gdn_layer"],
            },
            compute_actions_per_core(graph if not resident else apply_p_x_residency(graph, banks)[0]),
            local_sram_traffic_per_core(graph if not resident else apply_p_x_residency(graph, banks)[0]),
            nominal,
        )
        area = audited_p_area(4, calibrations, 1, banks)
        rows.append({
            "configuration": f"p4_sa1_sram{banks}_prefill",
            "phase": "prefill",
            "p_cores": 4,
            "sa_count": 1,
            "sram_banks_per_core": banks,
            "sram_capacity_kib_per_core": banks * 64,
            "cycles": anchor["event"]["makespan_cycles_per_gdn_layer"],
            "dram_total_bytes": anchor["event"]["dram_total_bytes"],
            "dram_read_bytes": anchor["event"]["dram_read_bytes"],
            "dram_write_bytes": anchor["event"]["dram_write_bytes"],
            "noc_leaf_bytes": anchor["event"]["noc_leaf_bytes"],
            "energy_j": energy["energy_j"],
            "energy_per_batch_j": energy["energy_per_batch_j"],
            "dynamic_energy_j": energy["energy_j"] - energy["breakdown_j"]["sram_leakage"],
            "edp_j_s": energy["edp_j_s"],
            "edp_per_batch_j_s": energy["edp_per_batch_j_s"],
            "p_area_mm2": area["total_mm2"],
            "capacity_feasible": True,
            "event_evidence": "new P65 event replay" if banks in (P_BASELINE_BANKS, P_FULL_X_BANKS) else "reused identical-graph P65 anchor; no new residency",
            "sensitivity_only": banks not in (P_BASELINE_BANKS, P_FULL_X_BANKS),
            "capacity_policy": policy,
            "event": anchor["event"],
            "energy": energy,
            "area": area,
        })
    return rows


def _p_decode_rows(nominal, calibrations) -> list[dict[str, Any]]:
    source = _load(P64_DECODE)
    graph = build_qwen35_decode_graph(batch=4, history_tokens=HISTORY)
    rows = []
    for banks in (P_BASELINE_BANKS, P_FULL_X_BANKS):
        event = source["event"]
        case = {
            "configuration": f"p4_sa1_sram{banks}_decode_h1024",
            "core_count": 4,
            "batch": 4,
            "history_tokens": HISTORY,
            "traffic_contract_per_core": decode_traffic_contract(graph),
            **event,
            "modeled_decode_step_cycles": event["makespan_cycles_per_gdn_layer"],
        }
        energy = evaluate_decode_energy(
            case,
            decode_compute_actions_per_core(graph),
            decode_local_sram_traffic_per_core(graph),
            nominal,
            physical_banks_per_core=banks,
        )
        area = audited_p_area(4, calibrations, 1, banks)
        rows.append({
            "configuration": case["configuration"],
            "phase": "decode",
            "p_cores": 4,
            "sa_count": 1,
            "sram_banks_per_core": banks,
            "sram_capacity_kib_per_core": banks * 64,
            "cycles": event["makespan_cycles_per_gdn_layer"],
            "dram_total_bytes": event["dram_total_bytes"],
            "noc_leaf_bytes": event["noc_leaf_bytes"],
            "energy_j": energy["energy_j"],
            "energy_per_batch_j": energy["energy_per_batch_j"],
            "dynamic_energy_j": energy["dynamic_energy_j"],
            "edp_j_s": energy["edp_j_s"],
            "edp_per_batch_j_s": energy["edp_per_batch_j_s"],
            "p_area_mm2": area["total_mm2"],
            "capacity_feasible": True,
            "event_evidence": "P64 event anchor reused; capacity cannot enable full-X Decode residency",
            "sensitivity_only": banks != P_BASELINE_BANKS,
            "event": event,
            "energy": energy,
            "area": area,
        })
    return rows


def _d_traffic_assertions(event: dict[str, Any], contract: dict[str, int]) -> None:
    expected = {
        "dram_weight_bytes": (contract["body_weight_kib"] + contract["lm_head_weight_kib"]) * KIB,
        "dram_x_bytes": contract["activation_read_kib"] * KIB,
        "dram_state_read_bytes": contract["gdn_state_read_kib"] * KIB,
        "dram_kv_read_bytes": contract["gqa_kv_read_kib"] * KIB,
        "dram_write_bytes": (
            contract["checkpoint_write_kib"]
            + contract["gqa_kv_append_kib"]
            + contract["gdn_state_write_kib"]
        ) * KIB,
        "noc_external_bytes": contract["external_noc_leaf_kib"] * KIB,
        "noc_activation_bytes": contract["linear_activation_input_kib"] * KIB,
    }
    for key, value in expected.items():
        assert event[key] == value, (key, event[key], value)


def _d_anchor(
    cores: int,
    cached_layers: int,
    source_graph: list[dict[str, Any]],
    nominal,
    calibrations,
) -> dict[str, Any]:
    name = f"d{cores}_t16_b8_h1024_gdn_cache{cached_layers}"
    path = ANCHORS / f"{name}.json"
    if path.is_file():
        print(f"loaded {path}", flush=True)
        return _load(path)
    graph, policy = apply_d_state_residency(source_graph, cached_layers)
    organization = d_state_cache_organization(cores, cached_layers)
    event = _event(graph, cores, partitioned=True)
    contract = partition_traffic_contract(graph)
    _d_traffic_assertions(event, contract)
    measured = decode_macs_per_core(graph)
    independent = independent_dtree_macs(BATCH, HISTORY)
    assert measured["body"] == independent["body"]
    assert measured["lm_head_padded"] == independent["lm_head"]
    case = {
        "configuration": name,
        "core_count": cores,
        "batch": BATCH,
        "history_tokens": HISTORY,
        "trees_per_core": TREES_PER_CORE,
        "activation_model": "explicit",
        **event,
        "modeled_decode_step_cycles": event["makespan_cycles_per_gdn_layer"],
        "traffic_contract_total": contract,
    }
    energy = evaluate_d_capacity_energy(case, graph, organization, nominal, calibrations)
    area = audited_d_capacity_area(cores, TREES_PER_CORE, organization, calibrations)
    row = {
        "configuration": name,
        "event": event,
        "energy": energy,
        "area": area,
        "sram_organization": organization,
        "capacity_policy": policy,
        "mac_audit": {"graph": measured, "independent": independent},
        "source": "new P65 warm-Decode operation-level event replay",
    }
    _write(path, row)
    print(f"{name}: cycles={event['makespan_cycles_per_gdn_layer']}", flush=True)
    return row


def _d_rows(cores: int, graph, nominal, calibrations) -> list[dict[str, Any]]:
    anchors = {
        cached: _d_anchor(cores, cached, graph, nominal, calibrations)
        for cached in D_CACHED_LAYERS
    }
    rows = []
    for cached in D_CACHED_LAYERS:
        anchor = anchors[cached]
        rows.append(_d_row(anchor, cached, static_extra=0, event_evidence="new P65 event replay"))
    static = anchors[0]
    organization = d_state_cache_organization(cores, 0, extra_static_banks=16)
    case = {
        "configuration": f"d{cores}_t16_b8_h1024_static16",
        "core_count": cores,
        "batch": BATCH,
        "history_tokens": HISTORY,
        "trees_per_core": TREES_PER_CORE,
        "activation_model": "explicit",
        **static["event"],
        "modeled_decode_step_cycles": static["event"]["makespan_cycles_per_gdn_layer"],
        "traffic_contract_total": static["event"]["traffic_contract_total"] if "traffic_contract_total" in static["event"] else partition_traffic_contract(apply_d_state_residency(graph, 0)[0]),
    }
    energy = evaluate_d_capacity_energy(case, graph, organization, nominal, calibrations)
    area = audited_d_capacity_area(cores, TREES_PER_CORE, organization, calibrations)
    static_row = {
        **static,
        "configuration": case["configuration"],
        "energy": energy,
        "area": area,
        "sram_organization": organization,
        "capacity_policy": {"cached_gdn_layers": 0, "extra_static_banks": 16},
    }
    rows.append(_d_row(static_row, 0, static_extra=16, event_evidence="reused D baseline; static area/leakage sensitivity only"))
    return rows


def _d_row(anchor: dict[str, Any], cached: int, static_extra: int, event_evidence: str) -> dict[str, Any]:
    event = anchor["event"]
    energy = anchor["energy"]
    organization = anchor["sram_organization"]
    return {
        "configuration": anchor["configuration"],
        "d_cores": event["core_count"],
        "trees_per_core": TREES_PER_CORE,
        "batch": BATCH,
        "history_tokens": HISTORY,
        "cached_gdn_layers": cached,
        "extra_static_banks": static_extra,
        "total_sram_banks": organization["total_banks"],
        "total_sram_capacity_kib": organization["total_capacity_kib"],
        "cycles": event["makespan_cycles_per_gdn_layer"],
        "dram_total_bytes": event["dram_total_bytes"],
        "dram_state_read_bytes": event["dram_state_read_bytes"],
        "dram_write_bytes": event["dram_write_bytes"],
        "noc_leaf_bytes": event["noc_leaf_bytes"],
        "energy_j": energy["energy_j"],
        "energy_per_batch_j": energy["energy_per_batch_j"],
        "dynamic_energy_j": energy["dynamic_energy_j"],
        "edp_j_s": energy["edp_j_s"],
        "edp_per_batch_j_s": energy["edp_per_batch_j_s"],
        "d_area_mm2": anchor["area"]["total_mm2"],
        "capacity_feasible": True,
        "event_evidence": event_evidence,
        "sensitivity_only": static_extra > 0,
        "event": event,
        "energy": energy,
        "area": anchor["area"],
        "sram_organization": organization,
        "capacity_policy": anchor["capacity_policy"],
        "mac_audit": anchor["mac_audit"],
    }


def _summary(rows: list[dict[str, Any]], capacity_key: str) -> dict[str, Any]:
    best_cycles = min(row["cycles"] for row in rows)
    cycle_knee = min(
        (row for row in rows if row["cycles"] <= 1.01 * best_cycles),
        key=lambda row: row[capacity_key],
    )
    return {
        "best_cycles": best_cycles,
        "best_cycles_configuration": min(rows, key=lambda row: row["cycles"])["configuration"],
        "smallest_capacity_within_1pct_of_best_cycles": cycle_knee[capacity_key],
        "cycle_knee_configuration": cycle_knee["configuration"],
        "lowest_energy_configuration": min(rows, key=lambda row: row["energy_j"])["configuration"],
        "lowest_edp_configuration": min(rows, key=lambda row: row["edp_j_s"])["configuration"],
        "smallest_area_configuration": min(rows, key=lambda row: row.get("p_area_mm2", row.get("d_area_mm2")))["configuration"],
    }


def _comparison(rows: list[dict[str, Any]], capacity_key: str, start: int, end: int, area_key: str) -> dict[str, Any]:
    one = next(row for row in rows if row[capacity_key] == start)
    two = next(row for row in rows if row[capacity_key] == end)
    return {
        "from": one["configuration"],
        "to": two["configuration"],
        "cycle_speedup": one["cycles"] / two["cycles"],
        "dram_bytes_saved": one["dram_total_bytes"] - two["dram_total_bytes"],
        "dram_reduction_percent": 100 * (1 - two["dram_total_bytes"] / one["dram_total_bytes"]),
        "energy_change_percent": 100 * (two["energy_j"] / one["energy_j"] - 1),
        "edp_change_percent": 100 * (two["edp_j_s"] / one["edp_j_s"] - 1),
        "area_change_mm2": two[area_key] - one[area_key],
        "area_change_percent": 100 * (two[area_key] / one[area_key] - 1),
    }


def _manifest() -> None:
    files = sorted(path for path in OUTPUT.parent.rglob("*.json") if path.name != "manifest.sha256.json")
    entries = []
    for path in files:
        entries.append({
            "path": str(path.relative_to(OUTPUT.parent)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        })
    _write(OUTPUT.parent / "manifest.sha256.json", {"files": entries})


def main() -> None:
    nominal = sensitivity_configs()["nominal"]
    calibrations = load_physical_calibrations(ROOT)
    prefill_graph = build_qwen35_prefill_graph(
        vector_lanes=256,
        group_buffers=2,
        ffn_mode="full_h",
        lm_head_core_count=4,
        lm_head_active_batch=4,
    )
    p_prefill = _p_prefill_rows(prefill_graph, nominal, calibrations)
    p_decode = _p_decode_rows(nominal, calibrations)
    d_rows = []
    for cores in D_CANDIDATES:
        graph = build_dtree_partition_graph(
            batch=BATCH,
            history_tokens=HISTORY,
            trees_per_core=TREES_PER_CORE,
            core_count=cores,
            activation_model="explicit",
        )
        d_rows.extend(_d_rows(cores, graph, nominal, calibrations))

    for rows in (p_prefill, p_decode):
        assert all(row["event"]["operation_count"] == rows[0]["event"]["operation_count"] for row in rows)
    for cores in D_CANDIDATES:
        rows = [row for row in d_rows if row["d_cores"] == cores and row["extra_static_banks"] == 0]
        reference = rows[0]
        for row in rows:
            assert row["mac_audit"] == reference["mac_audit"]
            assert row["event"]["operation_count"] == reference["event"]["operation_count"]
            expected_remaining = 1 - row["cached_gdn_layers"] / 24
            assert row["dram_state_read_bytes"] == round(reference["dram_state_read_bytes"] * expected_remaining)
            assert row["event"]["dram_weight_bytes"] == reference["event"]["dram_weight_bytes"]
            assert row["event"]["dram_kv_read_bytes"] == reference["event"]["dram_kv_read_bytes"]

    document = {
        "schema": "tvsim.qwen35_sram_capacity_dse.v1",
        "scope": {
            "workload": "Qwen3.5-9B Hybrid3D/GDN; P4/SA1 full-H dual-input-group Prefill and h=1024 Decode; D4/D8 T16 B8 explicit-activation h=1024 warm Decode",
            "p_matrix": "P4/SA1 67/80/96/112/122/123/128 banks per core for Prefill; 67/123 for Decode; 66-bank rejected point",
            "d_matrix": "D4/T16 and D8/T16 with 0/1/6/12/18/24 warm-resident GDN layers plus an uncached +16-bank static point; one-bank-short rejected points",
            "event_boundary": "new operation-level events at each D cache point and P67/P123 Prefill; intermediate P points and P Decode expansion explicitly reuse unchanged graphs; no beat-level NoC or command-level DRAM",
            "energy": "action/byte dynamic energy plus exact-bank SRAM leakage and D-tree leakage; P Decode and Prefill use existing P42/P39 coefficients",
            "area": "audited P-only or D-only component proxies, excluding NoC, DMA, PHY, controller and P&R overhead",
            "time_unit": "cycles; EDP uses seconds at 500 MHz",
        },
        "calibrations": {
            "sram_bank_area_mm2": calibrations.sram_bank_area_mm2,
            "sram_bank_leakage_mw": calibrations.sram_bank_leakage_w * 1e3,
            "dtree_leakage_uw": calibrations.dtree_leakage_w * 1e6,
            "source_paths": calibrations.source_paths,
        },
        "rejected_capacity_points": [
            {"side": "P", "configuration": "p4_sa1_sram66_prefill", "banks_per_core": 66, "reason": "full-H dual-input-group live set requires 67 banks"},
            *[
                {"side": "D", "configuration": f"d{cores}_baseline_minus1", "total_banks": d_state_cache_organization(cores, 0)["total_banks"] - 1, "reason": "below the existing per-core working-set bank allocation"}
                for cores in D_CANDIDATES
            ],
        ],
        "p_prefill_results": p_prefill,
        "p_decode_results": p_decode,
        "d_decode_results": d_rows,
        "comparisons": {
            "p_full_x_vs_baseline": _comparison(p_prefill, "sram_banks_per_core", 67, 123, "p_area_mm2"),
            "p_decode_expansion": _comparison(p_decode, "sram_banks_per_core", 67, 123, "p_area_mm2"),
            **{
                f"d{cores}_all_state_vs_baseline": _comparison(
                    [row for row in d_rows if row["d_cores"] == cores],
                    "cached_gdn_layers", 0, 24, "d_area_mm2",
                )
                for cores in D_CANDIDATES
            },
        },
        "summary": {
            "p_prefill": _summary(p_prefill, "sram_banks_per_core"),
            "p_decode": _summary(p_decode, "sram_banks_per_core"),
            **{
                f"d{cores}_decode": _summary(
                    [row for row in d_rows if row["d_cores"] == cores], "total_sram_banks"
                )
                for cores in D_CANDIDATES
            },
        },
        "kv_residency_boundary": {
            "baseline_historical_kv_dram_read_bytes": d_rows[0]["event"]["dram_kv_read_bytes"],
            "status": "not included in event DSE; full-history KV requires per-batch/layer address allocation and grows with history, unlike the fixed per-layer GDN state cache",
        },
        "limitations": [
            "P full-X rows are a warm/cold Prefill graph policy with initial X reads and final X writes retained; intermediate static capacities have no timing benefit by construction",
            "D cached-state rows are steady-state warm-Decode proxies and exclude the one-time fill cost; KV and all linear weights still stream from DRAM",
            "D cached-state capacity is an allocation proxy; persistent address mapping, per-bank schedule, banking conflicts and history growth are not closed",
            "No complete-Lout, multi-request QoS, power gating, thermal, silicon or global-optimum claim is made",
        ],
    }
    _write(OUTPUT, document)
    _manifest()
    print(json.dumps(document["comparisons"], indent=2), flush=True)
    print(json.dumps(document["summary"], indent=2), flush=True)
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
