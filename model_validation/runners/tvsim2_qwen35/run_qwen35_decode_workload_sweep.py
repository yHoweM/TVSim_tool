"""P41: B/Lin first-Decode and B8/Lin1024 Lout-endpoint event sweep."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.gdn_global_broadcast import schedule_global_gdn
from model_validation.runners.tvsim2_qwen35.qwen35_decode_graph import (
    SA_MACS_PER_CYCLE,
    build_qwen35_decode_graph,
    decode_macs_per_core,
    independent_decode_macs_per_core,
    lm_head_tiles_per_core,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_decode_global import traffic_contract
from tvsim_core.targets.qwen35 import FREQUENCY_HZ

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_decode_workload_sweep/"
    "qwen35_decode_workload_sweep_v1.json"
)
CASE_DIR = OUTPUT.parent / "cases"
KIB = 1024
MIB = KIB * KIB


def workload_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for batch in (1, 2, 4, 8):
        for input_tokens in (256, 512, 1024):
            cases.append(
                {
                    "name": f"first_b{batch}_lin{input_tokens}",
                    "phase": "first_cached_decode",
                    "batch": batch,
                    "input_tokens": input_tokens,
                    "output_tokens": None,
                    "decode_step": 1,
                    "history_tokens": input_tokens,
                }
            )
    for output_tokens in (256, 512, 1024):
        decode_step = output_tokens - 1
        cases.append(
            {
                "name": f"last_b8_lin1024_lout{output_tokens}",
                "phase": "last_cached_decode",
                "batch": 8,
                "input_tokens": 1024,
                "output_tokens": output_tokens,
                "decode_step": decode_step,
                "history_tokens": 1024 + decode_step - 1,
            }
        )
    return cases


def _audit_graph(ops: list[dict[str, Any]], batch: int, history_tokens: int) -> dict[str, Any]:
    measured = decode_macs_per_core(ops)
    independent = independent_decode_macs_per_core(batch, history_tokens)
    for key in ("body", "lm_head_padded", "total_padded"):
        assert measured[key] == independent[key], (key, measured[key], independent[key])
    lm_ops = [op for op in ops if op["kind"] == "lm_head"]
    assert len(lm_ops) == lm_head_tiles_per_core(batch)
    assert batch * len(lm_ops) >= 1940
    assert batch * len(lm_ops) - 1940 < batch
    return {
        "per_core": measured,
        "independent_closed_form": independent,
        "lm_head_tiles_per_core": len(lm_ops),
        "lm_head_physical_tiles_all_cores": batch * len(lm_ops),
        "lm_head_logical_tiles_all_cores": 1940,
    }


def main() -> None:
    cases = workload_cases()
    only = os.environ.get("QWEN35_DECODE_SWEEP_ONLY")
    if only:
        cases = [case for case in cases if case["name"] == only]
        if not cases:
            raise ValueError(f"unknown Decode sweep configuration {only}")
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    graphs: dict[tuple[int, int], list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    for case in cases:
        case_path = CASE_DIR / f"{case['name']}.json"
        if case_path.exists() and not os.environ.get("QWEN35_DECODE_SWEEP_REBUILD"):
            row = json.loads(case_path.read_text())
            rows.append(row)
            print(f"loaded {case_path}", flush=True)
            if only:
                return
            continue
        batch = case["batch"]
        history = case["history_tokens"]
        key = (batch, history)
        if key not in graphs:
            graphs[key] = build_qwen35_decode_graph(batch=batch, history_tokens=history)
        graph = graphs[key]
        contract = traffic_contract(graph)
        mac_audit = _audit_graph(graph, batch, history)
        result = schedule_global_gdn(
            graph,
            core_count=batch,
            delivery="broadcast",
            dram_bytes_per_cycle=128,
            leaf_fifo_kib=32,
            port_model="1r1w",
            dram_arbitration="round_robin",
        )
        expected_weight = (
            contract["body_weight_kib"] + batch * contract["lm_head_weight_kib"]
        ) * KIB
        expected_write = (
            contract["checkpoint_write_kib"]
            + contract["gqa_kv_append_kib"]
            + contract["gdn_state_write_kib"]
        ) * KIB * batch
        audit = {
            "expected_dram_weight_bytes": expected_weight,
            "expected_activation_read_bytes": contract["activation_read_kib"] * KIB * batch,
            "expected_gdn_state_read_bytes": contract["gdn_state_read_kib"] * KIB * batch,
            "expected_gqa_kv_read_bytes": contract["gqa_kv_read_kib"] * KIB * batch,
            "expected_write_bytes": expected_write,
            "expected_noc_leaf_bytes": contract["noc_leaf_per_core_kib"] * KIB * batch,
        }
        assert result["dram_weight_bytes"] == audit["expected_dram_weight_bytes"]
        assert result["dram_x_bytes"] == audit["expected_activation_read_bytes"]
        assert result["dram_state_read_bytes"] == audit["expected_gdn_state_read_bytes"]
        assert result["dram_kv_read_bytes"] == audit["expected_gqa_kv_read_bytes"]
        assert result["dram_write_bytes"] == audit["expected_write_bytes"]
        assert result["noc_leaf_bytes"] == audit["expected_noc_leaf_bytes"]
        cycles = result["makespan_cycles_per_gdn_layer"]
        time_s = cycles / FREQUENCY_HZ
        sa_busy = max(core["sa_busy_cycles"] for core in result["per_core"])
        row = {
            **case,
            "configuration": case["name"],
            "visible_context_tokens": history + 1,
            "generated_token_index": case["decode_step"] + 1,
            **result,
            "modeled_decode_step_cycles": cycles,
            "modeled_decode_step_time_s": time_s,
            "modeled_tpot_proxy_s": time_s,
            "modeled_tokens_per_second_per_batch": 1 / time_s,
            "modeled_aggregate_tokens_per_second": batch / time_s,
            "traffic_contract_per_core": contract,
            "traffic_audit": audit,
            "mac_audit": mac_audit,
            "fixed_body_weight_mib_per_core": contract["body_weight_kib"] / 1024,
            "history_kv_mib_per_core": contract["gqa_kv_read_kib"] / 1024,
            "sa_utilization": {
                "body_macs_over_end_to_end_array_capacity": mac_audit["per_core"]["body"] / (cycles * SA_MACS_PER_CYCLE),
                "all_macs_over_busy_sa_capacity": mac_audit["per_core"]["total_padded"] / (sa_busy * SA_MACS_PER_CYCLE),
            },
            "completion_spread_cycles": max(core["completion_cycle"] for core in result["per_core"])
            - min(core["completion_cycle"] for core in result["per_core"]),
        }
        case_path.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(
            f"{case['name']:31s} history={history:4d} cycles={cycles:11d} "
            f"time={time_s:.6f}s DRAM={result['dram_total_bytes'] / MIB:9.2f} MiB",
            flush=True,
        )
        if only:
            return

    by_name = {row["configuration"]: row for row in rows}
    first = [row for row in rows if row["phase"] == "first_cached_decode"]
    last = [row for row in rows if row["phase"] == "last_cached_decode"]
    first_b8_l1024 = by_name["first_b8_lin1024"]
    last_l1024 = by_name["last_b8_lin1024_lout1024"]

    def compact(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "configuration": row["configuration"],
            "batch": row["batch"],
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            "history_tokens": row["history_tokens"],
            "visible_context_tokens": row["visible_context_tokens"],
            "cycles": row["modeled_decode_step_cycles"],
            "time_s_at_500MHz": row["modeled_decode_step_time_s"],
            "aggregate_tokens_per_second": row["modeled_aggregate_tokens_per_second"],
            "dram_mib": row["dram_total_bytes"] / MIB,
            "noc_leaf_mib": row["noc_leaf_bytes"] / MIB,
            "history_kv_mib_per_core": row["history_kv_mib_per_core"],
            "body_sa_utilization": row["sa_utilization"]["body_macs_over_end_to_end_array_capacity"],
        }

    result = {
        "schema": "tvsim.qwen35_decode_workload_sweep.v1",
        "scope": {
            "model": "Qwen3.5-9B P-only cached Decode; full 32-layer body and full logical-vocabulary LM Head",
            "first_decode": "B=1/2/4/8 and Lin=256/512/1024; history=Lin, visible context=Lin+1",
            "last_decode": "B=8, Lin=1024; Lout=256/512/1024; cached step=Lout-1, history=Lin+Lout-2, visible context=Lin+Lout-1",
            "lm_head": "1940 logical N tiles covered for every B; per-core tiles=ceil(1940/B), with padding only at B=8",
            "memory": "8P-or-active-B Broadcast, shared 64 GB/s DRAM, per-core 256-B/cycle NoC/DMA, 32-KiB dual-slot FIFO, 1R1W ports",
            "time_unit": "cycles; seconds and token/s are explicitly 500-MHz single-step proxies, not full-sequence measurements",
        },
        "results": rows,
        "summary": {
            "configurations": len(rows),
            "first_cached_decode": [compact(row) for row in first],
            "last_cached_decode_endpoints": [compact(row) for row in last],
            "fixed_body_weight_mib_per_core": first_b8_l1024["fixed_body_weight_mib_per_core"],
            "history_kv_bytes_per_core_formula": "8 GQA layers * history_tokens * 2048 B = history_tokens * 16 KiB",
            "b8_lin1024_first_to_lout1024_last_cycle_growth_percent": 100 * (
                last_l1024["modeled_decode_step_cycles"] / first_b8_l1024["modeled_decode_step_cycles"] - 1
            ),
            "b8_lin1024_first_to_lout1024_last_kv_growth_percent": 100 * (
                last_l1024["history_kv_mib_per_core"] / first_b8_l1024["history_kv_mib_per_core"] - 1
            ),
            "b8_lin1024_first_to_lout1024_last_dram_growth_percent": 100 * (
                last_l1024["dram_total_bytes"] / first_b8_l1024["dram_total_bytes"] - 1
            ),
            "full_lout_sequences_simulated": False,
        },
        "limitations": [
            "Only first cached steps and final cached-step endpoints are replayed; no full Lout cycle integration or average TPOT is claimed",
            "All rows use the P-only M=1 body baseline and weight Broadcast; D-core and P/D scheduling are not compared",
            "Embedding lookup, global vocabulary reduction, sampling, EOS and early exit are not closed",
            "Fractional-KiB KV tails are exact in bytes, but NoC/DRAM remain operation-level abstract resources",
            "Decode energy, thermal, mixed service and production-kernel/RTL validation remain subsequent work",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
