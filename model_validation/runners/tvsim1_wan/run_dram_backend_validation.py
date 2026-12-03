#!/usr/bin/env python3
"""Exercise the real External-frontend LPDDR5 Ramulator binding."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tvsim_core.memory.ramulator import create_public_lpddr5_simulation


def run_pattern(addresses: list[int]) -> dict:
    simulation = create_public_lpddr5_simulation()
    tx_bytes = simulation.transaction_bytes
    pending = list(enumerate(addresses))
    completions = []
    for _ in range(200_000):
        if pending:
            index, address = pending[0]
            if simulation.try_send(f"r{index}", address, False, 0, tx_bytes):
                pending.pop(0)
        simulation.tick()
        completions.extend(simulation.take_completions())
        if not pending and simulation.pending == 0:
            break
    else:
        raise RuntimeError("Ramulator pattern did not drain")
    latencies = [item["depart"] - item["arrive"] for item in completions]
    result = {
        "requests": len(completions),
        "transaction_bytes": tx_bytes,
        "tck_ns": simulation.tCK_ns,
        "master_ticks": simulation.master_ticks,
        "mean_request_cycles": statistics.fmean(latencies),
        "max_request_cycles": max(latencies),
        "deterministic_departures": [item["depart"] for item in completions],
    }
    simulation.finalize()
    return result


def main() -> None:
    sequential_addresses = [index * 32 for index in range(16)]
    conflict_addresses = [index * (1 << 18) for index in range(16)]
    first = run_pattern(sequential_addresses)
    replay = run_pattern(sequential_addresses)
    conflict = run_pattern(conflict_addresses)
    result = {
        "evidence_status": "public_ramulator_component_execution",
        "scope": "LPDDR5 request acceptance, command timing, callback, and deterministic replay",
        "not_established": [
            "HBF command accuracy",
            "end-to-end memory-model MAPE",
            "LPDDR5 refresh as an application bottleneck",
        ],
        "sequential": first,
        "sequential_replay_identical": (
            first["deterministic_departures"] == replay["deterministic_departures"]
        ),
        "strided_conflict_stress": conflict,
    }
    evidence_dir = ROOT / "model_validation" / "evidence" / "tvsim_core"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "ramulator_component.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    lines = [
        "# Ramulator LPDDR5 component validation",
        "",
        f"- Requests per pattern: {first['requests']}",
        f"- Transaction width: {first['transaction_bytes']} B",
        f"- tCK: {first['tck_ns']} ns",
        f"- Deterministic replay: {result['sequential_replay_identical']}",
        f"- Sequential mean request latency: {first['mean_request_cycles']:.2f} cycles",
        f"- Conflict-stress mean request latency: {conflict['mean_request_cycles']:.2f} cycles",
        "",
        "This proves the in-process request/tick/callback path. It does not establish HBF",
        "command accuracy, end-to-end memory MAPE, or an application-level refresh bottleneck.",
    ]
    (evidence_dir / "ramulator_component.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
