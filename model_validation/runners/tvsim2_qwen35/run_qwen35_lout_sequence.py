"""P49: full-Lout integration from real event anchors, with held-out midpoints.

Not every token is event-replayed.  Cycles and active energy are piecewise-linear
inside audited 128-token KV intervals; held-out midpoints quantify that proxy.
"""
from __future__ import annotations

import json
import os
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
    independent_decode_macs_per_core,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_decode_graph import independent_dtree_macs
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_energy import evaluate_dtree_partition_energy
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_partition_graph import (
    build_dtree_partition_graph,
    partition_traffic_contract,
)
from model_validation.runners.tvsim2_qwen35.qwen35_dtree_physical import evaluate_dtree_physical, load_physical_calibrations
from model_validation.runners.tvsim2_qwen35.qwen35_prefill_energy import sensitivity_configs
from model_validation.runners.tvsim2_qwen35.qwen35_shared_activation import (
    add_shared_activation_stores,
    shared_activation_contract,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

ROOT = Path(__file__).resolve().parents[3]
P39 = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_prefill_energy/qwen35_prefill_energy_v1.json"
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"
BATCH = 8
LIN = 1024
LOUTS = (256, 512, 1024)
MODES = ("p_only", "d4", "d8")
VALIDATION_HISTORIES = (1089, 1985)


def anchor_histories() -> list[int]:
    last = LIN + max(LOUTS) - 2
    values = {LIN, LIN + 1, last}
    for boundary in range(1152, last + 1, 128):
        values.update((boundary, boundary + 1))
    return sorted(values)


def interpolate(anchors: dict[int, float], history: int) -> float:
    if history in anchors:
        return anchors[history]
    lower = max(h for h in anchors if h < history)
    upper = min(h for h in anchors if h > history)
    fraction = (history - lower) / (upper - lower)
    return anchors[lower] + fraction * (anchors[upper] - anchors[lower])


def _compact(row: dict[str, Any], mode: str, history: int) -> dict[str, Any]:
    return {
        "configuration": f"{mode}_b8_h{history}",
        "mode": mode,
        "batch": BATCH,
        "history_tokens": history,
        "cycles": row["cycles"],
        "active_energy_j": row["energy_j"],
        "dynamic_energy_j": row["dynamic_energy_j"],
        "dram_total_bytes": row["conservation"]["dram_total_bytes"] if mode != "p_only" else row.get("dram_total_bytes"),
        "noc_leaf_bytes": row["conservation"]["noc_leaf_bytes"] if mode != "p_only" else row.get("noc_leaf_bytes"),
        "area": row.get("area"),
        "sram_organization": row.get("sram_organization"),
        "trees_per_core": row.get("trees_per_core"),
    }


def run_anchor(
    mode: str,
    history: int,
    calibrations,
    nominal,
    anchor_dir: Path = ANCHOR_DIR,
    trees_per_core: int = 16,
) -> dict[str, Any]:
    anchor_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if trees_per_core == 16 else f"_t{trees_per_core}"
    path = anchor_dir / f"{mode}{suffix}_h{history}.json"
    if path.exists() and not os.environ.get("QWEN35_LOUT_REBUILD"):
        return json.loads(path.read_text(encoding="utf-8"))
    if mode == "p_only":
        graph = build_qwen35_decode_graph(batch=BATCH, history_tokens=history)
        event = schedule_global_gdn(
            graph, core_count=BATCH, delivery="broadcast", dram_bytes_per_cycle=128,
            leaf_fifo_kib=32, port_model="1r1w", dram_arbitration="round_robin",
        )
        cycles = event["makespan_cycles_per_gdn_layer"]
        case = {
            "configuration": f"p_only_b8_h{history}", "batch": BATCH,
            "history_tokens": history, **event,
            "modeled_decode_step_cycles": cycles,
            "traffic_contract_per_core": traffic_contract(graph),
        }
        measured = decode_macs_per_core(graph)
        expected = independent_decode_macs_per_core(BATCH, history)
        assert measured["total_padded"] == expected["total_padded"]
        energy = evaluate_decode_energy(
            case, decode_compute_actions_per_core(graph),
            decode_local_sram_traffic_per_core(graph), nominal,
        )
        row = _compact(energy, mode, history)
        row["dram_total_bytes"] = event["dram_total_bytes"]
        row["noc_leaf_bytes"] = event["noc_leaf_bytes"]
    else:
        cores = int(mode[1:])
        graph = build_dtree_partition_graph(
            batch=BATCH, history_tokens=history, trees_per_core=trees_per_core,
            core_count=cores, activation_model="explicit",
        )
        graph = add_shared_activation_stores(graph, BATCH)
        shared = shared_activation_contract(graph)
        event = schedule_dtree_partition(
            graph, core_count=cores, dram_bytes_per_cycle=128,
            activation_bytes_per_cycle=256, leaf_fifo_kib=32, port_model="1rw",
        )
        cycles = event["makespan_cycles_per_gdn_layer"]
        contract = partition_traffic_contract(graph)
        measured = decode_macs_per_core(graph)
        expected = independent_dtree_macs(BATCH, history)
        assert measured["total_padded"] == expected["total"]
        case = {
            "configuration": f"{mode}{suffix}_b8_h{history}", "batch": BATCH,
            "history_tokens": history, "trees_per_core": trees_per_core,
            "activation_model": "explicit", **event,
            "modeled_decode_step_cycles": cycles,
            "traffic_contract_total": contract,
            "mac_audit": {"graph": measured, "independent": expected},
        }
        energy = evaluate_dtree_partition_energy(case, graph, nominal)
        coefficients = energy["coefficients"]
        extra = {
            "noc_producer_write": shared["write_bytes"] * coefficients["noc_leaf_pj_per_byte"] * 1e-12,
            "shared_sram_read": shared["read_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
            "shared_sram_write": shared["write_bytes"] * coefficients["sram_write_pj_per_byte"] * 1e-12,
            "producer_local_read": shared["write_bytes"] * coefficients["sram_read_pj_per_byte"] * 1e-12,
        }
        case["energy_model"] = {
            **energy, "dynamic_energy_j": energy["dynamic_energy_j"] + sum(extra.values())
        }
        physical = evaluate_dtree_physical(case, calibrations)
        row = _compact(physical, mode, history)
        row["shared_activation"] = shared
        row["shared_activation_extra_dynamic_energy_j"] = extra
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"anchor {mode:6s} h={history:4d} cycles={row['cycles']:11d} E={row['active_energy_j']:.6f} J", flush=True)
    return row


def main() -> None:
    calibrations = load_physical_calibrations(ROOT)
    nominal = sensitivity_configs()["nominal"]
    histories = anchor_histories()
    anchors = {mode: {h: run_anchor(mode, h, calibrations, nominal) for h in histories} for mode in MODES}
    validation = []
    for mode in MODES:
        for history in VALIDATION_HISTORIES:
            actual = run_anchor(mode, history, calibrations, nominal)
            cycles = {h: row["cycles"] for h, row in anchors[mode].items()}
            energy = {h: row["active_energy_j"] for h, row in anchors[mode].items()}
            predicted_cycles = interpolate(cycles, history)
            predicted_energy = interpolate(energy, history)
            validation.append({
                "mode": mode, "history_tokens": history,
                "actual_cycles": actual["cycles"], "predicted_cycles": predicted_cycles,
                "cycle_error_percent": 100 * (predicted_cycles / actual["cycles"] - 1),
                "actual_active_energy_j": actual["active_energy_j"],
                "predicted_active_energy_j": predicted_energy,
                "energy_error_percent": 100 * (predicted_energy / actual["active_energy_j"] - 1),
            })
    prefill = next(
        row for row in json.loads(P39.read_text(encoding="utf-8"))["results"]
        if row["configuration"] == "8p_full_h_broadcast_64GBps_2group"
    )
    rows = []
    for lout in LOUTS:
        step_histories = list(range(LIN, LIN + lout - 1))
        for mode in MODES:
            cycle_map = {h: row["cycles"] for h, row in anchors[mode].items()}
            energy_map = {h: row["active_energy_j"] for h, row in anchors[mode].items()}
            step_cycles = [interpolate(cycle_map, h) for h in step_histories]
            step_active_energy = [interpolate(energy_map, h) for h in step_histories]
            decode_cycles = sum(step_cycles)
            decode_time = decode_cycles / FREQUENCY_HZ
            active_decode_energy = sum(step_active_energy)
            total_cycles = prefill["cycles"] + decode_cycles
            total_time = total_cycles / FREQUENCY_HZ
            d_idle_prefill = 0.0
            d_idle_decode = 0.0
            p_idle_decode = 0.0
            if mode != "p_only":
                sample = anchors[mode][LIN]
                d_idle_power = (
                    sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
                    + sample["sram_organization"]["core_count"] * sample["trees_per_core"] * calibrations.dtree_leakage_w
                )
                d_idle_prefill = d_idle_power * prefill["time_s"]
                p_idle_decode = 8 * 67 * calibrations.sram_bank_leakage_w * decode_time
            else:
                cores = 8 if mode == "p_only" else int(mode[1:])
                # P-only is evaluated on both D4 and D8 hardware below.
            if mode == "p_only":
                variants = (("d4", anchors["d4"][LIN]), ("d8", anchors["d8"][LIN]))
            else:
                variants = ((mode, anchors[mode][LIN]),)
            for hardware, sample in variants:
                d_idle_power = (
                    sample["sram_organization"]["total_banks"] * calibrations.sram_bank_leakage_w
                    + sample["sram_organization"]["core_count"] * sample["trees_per_core"] * calibrations.dtree_leakage_w
                )
                d_idle_prefill = d_idle_power * prefill["time_s"]
                d_idle_decode = d_idle_power * decode_time if mode == "p_only" else 0.0
                decode_energy = active_decode_energy + p_idle_decode + d_idle_decode
                energy = prefill["energy_j"] + d_idle_prefill + decode_energy
                rows.append({
                    "configuration": f"8p_{hardware}_{mode}_b8_lin{LIN}_lout{lout}",
                    "batch": BATCH, "input_tokens": LIN, "output_tokens": lout,
                    "cached_decode_steps": lout - 1, "d_hardware": hardware, "decode_mode": mode,
                    "history_first": step_histories[0], "history_last": step_histories[-1],
                    "prefill_cycles": prefill["cycles"], "decode_cycles": decode_cycles,
                    "total_cycles": total_cycles, "ttft_proxy_s": prefill["time_s"],
                    "decode_time_s": decode_time, "total_time_s": total_time,
                    "average_tpot_proxy_s": decode_time / (lout - 1),
                    "aggregate_output_tokens_per_second": BATCH * lout / total_time,
                    "prefill_energy_j": prefill["energy_j"],
                    "decode_active_energy_j": active_decode_energy,
                    "prefill_d_idle_energy_j": d_idle_prefill,
                    "decode_p_idle_sram_energy_j": p_idle_decode,
                    "decode_d_idle_energy_j": d_idle_decode,
                    "decode_system_energy_j": decode_energy,
                    "energy_j": energy, "energy_per_batch_j": energy / BATCH,
                    "energy_per_output_token_j": energy / (BATCH * lout),
                    "edp_j_s": energy * total_time,
                    "edp_per_batch_j_s": energy * total_time / BATCH,
                    "step_cycles": step_cycles,
                    "step_active_energy_j": step_active_energy,
                    "integration": "piecewise-linear between real event anchors; not per-step event replay",
                })
    by_config = {row["configuration"]: row for row in rows}
    for row in rows:
        if row["decode_mode"] == "p_only":
            continue
        baseline = by_config[f"8p_{row['d_hardware']}_p_only_b8_lin{LIN}_lout{row['output_tokens']}"]
        row["comparison_vs_same_hardware_p_only"] = {
            "cycle_reduction_percent": 100 * (1 - row["total_cycles"] / baseline["total_cycles"]),
            "average_tpot_change_percent": 100 * (row["average_tpot_proxy_s"] / baseline["average_tpot_proxy_s"] - 1),
            "energy_reduction_percent": 100 * (1 - row["energy_j"] / baseline["energy_j"]),
            "edp_reduction_percent": 100 * (1 - row["edp_j_s"] / baseline["edp_j_s"]),
        }
    summary = {"configurations": len(rows), "by_lout": {}}
    for lout in LOUTS:
        subset = [row for row in rows if row["output_tokens"] == lout]
        summary["by_lout"][f"Lout{lout}"] = {
            "lowest_energy_configuration": min(subset, key=lambda row: row["energy_j"])["configuration"],
            "lowest_edp_configuration": min(subset, key=lambda row: row["edp_j_s"])["configuration"],
            "lowest_cycles_configuration": min(subset, key=lambda row: row["total_cycles"])["configuration"],
            "lowest_average_tpot_configuration": min(subset, key=lambda row: row["average_tpot_proxy_s"])["configuration"],
        }
    summary["held_out_max_abs_error_percent"] = {
        mode: {
            "cycles": max(abs(row["cycle_error_percent"]) for row in validation if row["mode"] == mode),
            "active_energy": max(abs(row["energy_error_percent"]) for row in validation if row["mode"] == mode),
        }
        for mode in MODES
    }
    result = {
        "schema": "tvsim.qwen35_lout_sequence.v1",
        "scope": {
            "workload": "B=8, Lin=1024, Lout=256/512/1024 including the Prefill token; cached steps=Lout-1",
            "history": "first history=1024; last history=1024+Lout-2",
            "anchors": "real event replay at both sides of every 128-token KV tile transition; 7-cycle D-tree and 1RW/shared activation for D4/D8",
            "integration": "piecewise-linear cycles and active energy inside KV intervals; held-out histories 1089 and 1985 are excluded from anchors",
            "idle": "P/D SRAM and D-tree static leakage integrated over the same phase cycles as P48",
            "time_unit": "cycles; seconds and TPOT explicitly at 500 MHz and remain sequence-model proxies",
        },
        "anchor_histories": histories,
        "anchors": anchors,
        "validation": validation,
        "results": rows,
        "summary": summary,
        "limitations": [
            "Full-Lout values use anchored interpolation, not an event replay at every token; held-out errors quantify but do not eliminate this approximation",
            "This is sequential single-request Prefill/Decode, not multi-request mixed-service scheduling",
            "Embedding, sampling, EOS/early exit and production kernels are not modeled",
            "Idle power includes SRAM and D-tree static leakage only; full vector/SFU/clock/NoC idle power remains open",
            "All results are modeled proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(
            f"{row['configuration']:42s} cycles={row['total_cycles']:12.0f} "
            f"TPOT={row['average_tpot_proxy_s']:.6f}s E={row['energy_j']:.6f}J EDP={row['edp_j_s']:.3f}J.s"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
