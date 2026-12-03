"""P51: arrival-spacing and Lout-mix sweep for mixed-service policies.

Nine synthetic traces reuse the P50 phase model.  The evidence stores metrics
and per-request summaries, not another copy of every token event; P50 retains
the complete event-level audit for the baseline mixed trace.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    POLICIES,
    MixedServiceScheduler,
    RequestSpec,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_mixed_service import (
    _comparison,
    load_service_inputs,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_mixed_service_sweep/qwen35_mixed_service_sweep_v1.json"
LOUT_MIXES = {
    "short": (256, 256, 256, 256),
    "mixed": (256, 512, 256, 1024),
    "long": (1024, 1024, 1024, 1024),
}
ARRIVAL_GAPS_PREFILL = (0, 4, 32)


def sweep_trace(louts: tuple[int, ...], gap_prefill: int, prefill_cycles: int) -> list[RequestSpec]:
    """Four requests with uniform arrival spacing in standalone-Prefill units."""
    return [
        RequestSpec(f"r{index}_l{lout}", index * gap_prefill * prefill_cycles, lout)
        for index, lout in enumerate(louts)
    ]


def _compact(result: dict) -> dict:
    compact = {key: value for key, value in result.items() if key != "events"}
    compact["decode_token_assignment"] = {
        "P": sum(
            event["phase"] == "decode" and event["resource"] == "P"
            for event in result["events"]
        ),
        "D": sum(event["resource"] == "D" for event in result["events"]),
    }
    compact["event_count"] = len(result["events"])
    return compact


def main() -> None:
    prefill_event, _, prefill_cost, decode_cost, p_static_w, d_static_w = load_service_inputs()
    prefill_cycles = prefill_event["makespan_cycles_per_gdn_layer"]
    scenarios = []
    for mix_name, louts in LOUT_MIXES.items():
        for gap in ARRIVAL_GAPS_PREFILL:
            scenario_id = f"{mix_name}_gap{gap}p"
            requests = sweep_trace(louts, gap, prefill_cycles)
            rows = []
            for policy in POLICIES:
                result = MixedServiceScheduler(
                    requests,
                    policy,
                    prefill_cost,
                    decode_cost,
                    dram_bytes_per_cycle=prefill_event["dram_bytes_per_cycle"],
                    p_static_power_w=p_static_w,
                    d_static_power_w=d_static_w,
                ).run()
                rows.append(_compact(result))
            p_only = next(row for row in rows if row["policy"] == "p_only")
            fixed = next(row for row in rows if row["policy"] == "fixed_pd")
            for row in rows:
                row["comparison_vs_same_hardware_p_only"] = _comparison(row, p_only)
                row["comparison_vs_fixed_pd"] = _comparison(row, fixed)
            scenarios.append({
                "scenario_id": scenario_id,
                "lout_mix": mix_name,
                "arrival_gap_prefill_cycles": gap,
                "arrival_gap_cycles": gap * prefill_cycles,
                "trace": [asdict(request) for request in requests],
                "results": rows,
                "winners": {
                    "throughput": max(rows, key=lambda row: row["aggregate_output_tokens_per_second"])["policy"],
                    "energy_per_token": min(rows, key=lambda row: row["energy_per_output_token_j"])["policy"],
                    "average_tpot": min(rows, key=lambda row: row["average_tpot_cycles"])["policy"],
                    "p95_tpot": min(rows, key=lambda row: row["p95_tpot_cycles"])["policy"],
                    "p95_ttft": min(rows, key=lambda row: row["p95_ttft_cycles"])["policy"],
                    "edp": min(rows, key=lambda row: row["edp_j_s"])["policy"],
                },
            })
            print(
                f"completed {scenario_id}: "
                + ", ".join(
                    f"{row['policy']}={row['aggregate_output_tokens_per_second']:.2f} token/s"
                    for row in rows
                ),
                flush=True,
            )
    borrow_wins = [
        scenario["scenario_id"] for scenario in scenarios
        if scenario["winners"]["throughput"] == "p_borrow"
    ]
    fixed_energy_wins = [
        scenario["scenario_id"] for scenario in scenarios
        if scenario["winners"]["energy_per_token"] == "fixed_pd"
    ]
    result = {
        "schema": "tvsim.qwen35_mixed_service_sweep.v1",
        "scope": {
            "hardware_and_costs": "same 8P+D8 and P38/P39/P49 costs as P50",
            "matrix": "Lout mixes short=4x256, mixed=256/512/256/1024, long=4x1024; uniform arrival gaps=0/4/32 standalone-Prefill cycles",
            "workload": "each scenario has four B=8, Lin=1024 requests; no EOS or early exit",
            "scheduling_and_dram": "unchanged P50 non-preemptive policies and 128 B/cycle max-min fair fluid contention",
            "metrics": "finite-trace throughput includes all arrivals and idle time; p95 uses nearest-rank; seconds are at 500 MHz",
            "evidence_detail": "all policy/request metrics retained; token event lists are not duplicated from P50",
        },
        "scenarios": scenarios,
        "summary": {
            "scenario_count": len(scenarios),
            "p_borrow_throughput_win_scenarios": borrow_wins,
            "fixed_pd_energy_win_scenarios": fixed_energy_wins,
            "winner_counts": {
                metric: {
                    policy: sum(scenario["winners"][metric] == policy for scenario in scenarios)
                    for policy in POLICIES
                }
                for metric in ("throughput", "energy_per_token", "average_tpot", "p95_tpot", "p95_ttft", "edp")
            },
        },
        "limitations": [
            "The 3x3 matrix is synthetic sensitivity coverage, not a measured arrival distribution or exhaustive DSE",
            "Finite-trace throughput is not steady-state admitted throughput; sparse traces include idle periods before the last completion",
            "Shared DRAM remains an average-bandwidth fluid proxy rather than operation-level or command-level contention",
            "Only B=8, Lin=1024 and P49-audited history values are covered",
            "P49 interpolation, missing production kernels, EOS, QoS, full idle power and power gating limitations remain",
            "All values are model proxies, not silicon measurements or physical signoff",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
