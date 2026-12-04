"""P96 decode-ready request grouping with explicit formation wait."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import percentile_nearest_rank
from tvsim_core.targets.qwen35 import FREQUENCY_HZ


@dataclass(frozen=True, slots=True)
class DecodeReadyRequest:
    request_id: str
    ready_cycle: float
    batch: int = 8
    history_tokens: int = 1024

    def __post_init__(self) -> None:
        if self.ready_cycle < 0 or self.batch != 8 or self.history_tokens != 1024:
            raise ValueError("P96 requires non-negative ready times and B8/history=1024 requests")


@dataclass(frozen=True, slots=True)
class GroupCost:
    cycles: float
    dram_weight_bytes: float
    dram_private_bytes: float
    dynamic_energy_j: float

    def __post_init__(self) -> None:
        if self.cycles <= 0 or min(
            self.dram_weight_bytes, self.dram_private_bytes, self.dynamic_energy_j
        ) < 0:
            raise ValueError("group cycles must be positive and traffic/energy non-negative")


class GroupedDecodeScheduler:
    def __init__(
        self,
        requests: list[DecodeReadyRequest],
        costs: dict[int, GroupCost],
        *,
        max_group_size: int,
        formation_timeout_cycles: float,
        frequency_hz: float = FREQUENCY_HZ,
    ) -> None:
        if not requests or len({request.request_id for request in requests}) != len(requests):
            raise ValueError("requests must be non-empty with unique IDs")
        if set(costs) != {1, 2, 4}:
            raise ValueError("P96 requires audited G1/G2/G4 costs")
        if max_group_size not in costs or formation_timeout_cycles < 0:
            raise ValueError("invalid maximum group size or formation timeout")
        self.requests = sorted(requests, key=lambda request: (request.ready_cycle, request.request_id))
        self.costs = costs
        self.max_group_size = max_group_size
        self.timeout = float(formation_timeout_cycles)
        self.frequency_hz = frequency_hz

    def run(self) -> dict[str, Any]:
        pending: list[DecodeReadyRequest] = []
        events: list[dict[str, Any]] = []
        request_rows: dict[str, dict[str, Any]] = {}
        next_arrival = 0
        running: dict[str, Any] | None = None
        time = 0.0
        formation_idle_cycles = 0.0
        while len(request_rows) < len(self.requests):
            while next_arrival < len(self.requests) and self.requests[next_arrival].ready_cycle <= time + 1e-9:
                pending.append(self.requests[next_arrival])
                next_arrival += 1
            if running is None and pending:
                oldest = pending[0].ready_cycle
                if len(pending) >= self.max_group_size or time + 1e-9 >= oldest + self.timeout:
                    available = min(len(pending), self.max_group_size)
                    group_size = max(size for size in self.costs if size <= available)
                    members = pending[:group_size]
                    del pending[:group_size]
                    cost = self.costs[group_size]
                    running = {
                        "group_id": len(events),
                        "request_ids": [request.request_id for request in members],
                        "group_size": group_size,
                        "effective_batch": sum(request.batch for request in members),
                        "ready_cycles": [request.ready_cycle for request in members],
                        "start_cycle": time,
                        "end_cycle": time + cost.cycles,
                        "cycles": cost.cycles,
                        "dram_weight_bytes": cost.dram_weight_bytes,
                        "dram_private_bytes": cost.dram_private_bytes,
                        "dynamic_energy_j": cost.dynamic_energy_j,
                    }
            candidates: list[float] = []
            if running is not None:
                candidates.append(running["end_cycle"])
            if next_arrival < len(self.requests):
                candidates.append(self.requests[next_arrival].ready_cycle)
            if running is None and pending:
                candidates.append(pending[0].ready_cycle + self.timeout)
            future = [candidate for candidate in candidates if candidate > time + 1e-9]
            if not future:
                raise RuntimeError("grouped Decode scheduler has no future event")
            next_time = min(future)
            if running is None and pending:
                formation_idle_cycles += next_time - time
            time = next_time
            if running is not None and running["end_cycle"] <= time + 1e-9:
                running["end_cycle"] = time
                events.append(running)
                for request_id, ready_cycle in zip(running["request_ids"], running["ready_cycles"], strict=True):
                    request_rows[request_id] = {
                        "request_id": request_id,
                        "ready_cycle": ready_cycle,
                        "group_id": running["group_id"],
                        "group_size": running["group_size"],
                        "start_cycle": running["start_cycle"],
                        "completion_cycle": time,
                        "ready_to_start_wait_cycles": running["start_cycle"] - ready_cycle,
                        "ready_to_completion_cycles": time - ready_cycle,
                    }
                running = None
        ordered_requests = [request_rows[request.request_id] for request in self.requests]
        waits = [row["ready_to_start_wait_cycles"] for row in ordered_requests]
        completions = [row["ready_to_completion_cycles"] for row in ordered_requests]
        output_tokens = sum(request.batch for request in self.requests)
        busy_cycles = sum(event["cycles"] for event in events)
        makespan_s = time / self.frequency_hz
        weight_bytes = sum(event["dram_weight_bytes"] for event in events)
        private_bytes = sum(event["dram_private_bytes"] for event in events)
        dynamic_energy = sum(event["dynamic_energy_j"] for event in events)
        return {
            "max_group_size": self.max_group_size,
            "formation_timeout_cycles": self.timeout,
            "requests": ordered_requests,
            "events": events,
            "group_count": len(events),
            "average_group_size": len(self.requests) / len(events),
            "makespan_cycles": time,
            "makespan_s_at_500mhz": makespan_s,
            "output_tokens": output_tokens,
            "aggregate_output_tokens_per_second": output_tokens / makespan_s,
            "average_ready_to_start_wait_cycles": mean(waits),
            "p95_ready_to_start_wait_cycles": percentile_nearest_rank(waits, 0.95),
            "average_ready_to_completion_cycles": mean(completions),
            "p95_ready_to_completion_cycles": percentile_nearest_rank(completions, 0.95),
            "group_formation_idle_cycles": formation_idle_cycles,
            "d_busy_cycles": busy_cycles,
            "d_idle_cycles": time - busy_cycles,
            "d_phase_utilization": busy_cycles / time,
            "dram_weight_bytes": weight_bytes,
            "dram_private_bytes": private_bytes,
            "dram_total_bytes": weight_bytes + private_bytes,
            "dram_weight_bytes_per_output_token": weight_bytes / output_tokens,
            "dynamic_energy_j": dynamic_energy,
            "dynamic_energy_per_output_token_j": dynamic_energy / output_tokens,
            "model": "non-preemptive D-side grouped steps; arrivals may join only at a group dispatch boundary",
        }
