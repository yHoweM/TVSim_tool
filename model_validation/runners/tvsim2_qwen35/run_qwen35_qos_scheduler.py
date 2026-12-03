"""P52: QoS-constrained mixed-service scheduling sensitivity.

The QoS thresholds are explicit synthetic assumptions: p95 TTFT <= 1.05x and
p95 TPOT <= 1.10x of the same-trace P-only baseline.  Prefill-priority DRAM and
an Lout<=512 P-borrow guard are evaluated independently and together.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import MixedServiceScheduler
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import load_service_inputs
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service_sweep import (
    LOUT_MIXES,
    _compact,
    sweep_trace,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_qos_scheduler/qwen35_qos_scheduler_v1.json"
TTFT_LIMIT = 1.05
TPOT_LIMIT = 1.10
POLICY_CONFIGS = (
    {"name": "p_only_fair", "policy": "p_only", "dram_policy": "fair", "guard": None},
    {"name": "fixed_fair", "policy": "fixed_pd", "dram_policy": "fair", "guard": None},
    {"name": "fixed_prefill", "policy": "fixed_pd", "dram_policy": "prefill_priority", "guard": None},
    {"name": "borrow_fair", "policy": "p_borrow", "dram_policy": "fair", "guard": None},
    {"name": "borrow_prefill", "policy": "p_borrow", "dram_policy": "prefill_priority", "guard": None},
    {"name": "guarded_fair", "policy": "p_borrow", "dram_policy": "fair", "guard": 512},
    {"name": "guarded_prefill", "policy": "p_borrow", "dram_policy": "prefill_priority", "guard": 512},
)


def main() -> None:
    prefill_event, _, prefill_cost, decode_cost, p_static_w, d_static_w = load_service_inputs()
    prefill_cycles = prefill_event["makespan_cycles_per_gdn_layer"]
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        requests = sweep_trace(louts, 4, prefill_cycles)
        rows = []
        for config in POLICY_CONFIGS:
            result = MixedServiceScheduler(
                requests,
                config["policy"],
                prefill_cost,
                decode_cost,
                dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
                dram_policy=config["dram_policy"],
                borrow_max_output_tokens=config["guard"],
                p_static_power_w=p_static_w,
                d_static_power_w=d_static_w,
            ).run()
            row = _compact(result)
            row["configuration"] = config["name"]
            rows.append(row)
        baseline = next(row for row in rows if row["configuration"] == "p_only_fair")
        for row in rows:
            row["qos"] = {
                "p95_ttft_ratio_vs_p_only": row["p95_ttft_cycles"] / baseline["p95_ttft_cycles"],
                "p95_tpot_ratio_vs_p_only": row["p95_tpot_cycles"] / baseline["p95_tpot_cycles"],
                "ttft_limit": TTFT_LIMIT,
                "tpot_limit": TPOT_LIMIT,
            }
            row["qos"]["feasible"] = (
                row["qos"]["p95_ttft_ratio_vs_p_only"] <= TTFT_LIMIT
                and row["qos"]["p95_tpot_ratio_vs_p_only"] <= TPOT_LIMIT
            )
        feasible = [row for row in rows if row["qos"]["feasible"]]
        scenarios.append({
            "scenario_id": f"{mix_name}_gap4p",
            "lout_mix": mix_name,
            "trace": [asdict(request) for request in requests],
            "results": rows,
            "selection": {
                "feasible_configurations": [row["configuration"] for row in feasible],
                "lowest_energy_per_token": min(
                    feasible, key=lambda row: row["energy_per_output_token_j"]
                )["configuration"] if feasible else None,
                "highest_throughput": max(
                    feasible, key=lambda row: row["aggregate_output_tokens_per_second"]
                )["configuration"] if feasible else None,
                "lowest_p95_tpot": min(
                    feasible, key=lambda row: row["p95_tpot_cycles"]
                )["configuration"] if feasible else None,
            },
        })
        print(
            f"completed {mix_name}_gap4p: feasible="
            f"{scenarios[-1]['selection']['feasible_configurations']}",
            flush=True,
        )
    result = {
        "schema": "tvsim.qwen35_qos_scheduler.v1",
        "scope": {
            "matrix": "short/mixed/long Lout mixes from P51, all with uniform arrival gap=4 Prefill cycles",
            "qos_assumption": "p95 TTFT <= 1.05x and p95 TPOT <= 1.10x of the same-trace P-only baseline; synthetic constraints, not user SLA",
            "dram_priority": "Prefill first receives its standalone average demand; Decode phases max-min share only the remainder at the same 128 B/cycle total",
            "borrow_guard": "P Decode is admitted only for requests with Lout<=512; D Decode remains available to every request",
            "policies": "P-only, fixed/borrow/guarded P-borrow crossed with fair/Prefill-priority DRAM where applicable",
            "evidence_detail": "metrics and per-request summaries retained; P50 contains the full baseline token events",
        },
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "feasible_counts": {
                config["name"]: sum(
                    next(row for row in scenario["results"] if row["configuration"] == config["name"])["qos"]["feasible"]
                    for scenario in scenarios
                )
                for config in POLICY_CONFIGS
            },
            "lowest_energy_selections": [
                scenario["selection"]["lowest_energy_per_token"] for scenario in scenarios
            ],
            "highest_throughput_selections": [
                scenario["selection"]["highest_throughput"] for scenario in scenarios
            ],
        },
        "limitations": [
            "The QoS thresholds and arrival traces are synthetic assumptions, not a measured SLA or production trace",
            "Prefill priority is an average-bandwidth fluid abstraction; real burst and command scheduling remain open",
            "The Lout guard assumes known output length and therefore does not model EOS or adaptive stopping",
            "Only B=8, Lin=1024, gap=4 Prefill cycles and P49-audited history values are covered",
            "No preemption, admission control, production kernels, full idle power or power gating is modeled",
            "All results are model proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
