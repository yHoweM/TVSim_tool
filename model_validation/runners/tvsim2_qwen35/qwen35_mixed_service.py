"""P50 token-level mixed-service scheduler with explicit shared-DRAM throttling.

Prefill and each cached Decode token are non-preemptive phases.  Their costs
come from P49's audited single-request sequence model.  Concurrent phases share
one DRAM through max-min fair fluid allocation; no phase can progress faster
than its standalone event-derived cycles.  This is a phase/token-level service
proxy, not a merged operation-level DAG or command-level DRAM simulation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import ceil
from statistics import mean
from typing import Callable, Literal

from tvsim_core.targets.qwen35 import FREQUENCY_HZ

Policy = Literal["p_only", "fixed_pd", "p_borrow"]
POLICIES = ("p_only", "fixed_pd", "p_borrow")


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: str
    arrival_cycle: int
    output_tokens: int
    batch: int = 8
    input_tokens: int = 1024

    def __post_init__(self) -> None:
        if self.arrival_cycle < 0 or self.output_tokens < 1:
            raise ValueError("arrival must be non-negative and Lout must be positive")
        if self.batch != 8 or self.input_tokens != 1024:
            raise ValueError("P50 is restricted to the audited B=8, Lin=1024 anchors")


@dataclass(frozen=True, slots=True)
class PhaseCost:
    cycles: float
    dram_bytes: float
    dynamic_energy_j: float

    def __post_init__(self) -> None:
        if self.cycles <= 0 or self.dram_bytes < 0 or self.dynamic_energy_j < 0:
            raise ValueError("phase cycles must be positive; bytes and energy non-negative")


@dataclass(slots=True)
class RunningPhase:
    request_id: str
    phase: Literal["prefill", "decode"]
    resource: Literal["P", "D"]
    cost: PhaseCost
    start_cycle: float
    history_tokens: int | None = None
    token_index: int | None = None
    remaining_cycles: float = 0.0
    remaining_dram_bytes: float = 0.0

    def __post_init__(self) -> None:
        self.remaining_cycles = self.cost.cycles
        self.remaining_dram_bytes = self.cost.dram_bytes


@dataclass(slots=True)
class RequestState:
    spec: RequestSpec
    prefill_start_cycle: float | None = None
    prefill_end_cycle: float | None = None
    decode_steps_done: int = 0
    history_tokens: int = 1024
    decode_completion_cycles: list[float] = field(default_factory=list)
    completion_cycle: float | None = None

    def __post_init__(self) -> None:
        self.history_tokens = self.spec.input_tokens


@dataclass(slots=True)
class ServiceStats:
    dynamic_energy_j: float = 0.0
    p_busy_cycles: float = 0.0
    d_busy_cycles: float = 0.0
    dram_bytes: float = 0.0
    dram_allocated_cycle_equivalent: float = 0.0
    dram_contention_cycles: float = 0.0
    dram_peak_allocated_bytes_per_cycle: float = 0.0


def allocate_dram(costs: list[PhaseCost], capacity: float) -> list[float]:
    """Max-min fair allocation of average phase demands, capped at capacity."""
    if capacity <= 0:
        raise ValueError("DRAM capacity must be positive")
    demands = [cost.dram_bytes / cost.cycles for cost in costs]
    if not demands or sum(demands) <= capacity:
        return demands
    allocation = [0.0] * len(demands)
    active = set(range(len(demands)))
    remaining = capacity
    while active:
        share = remaining / len(active)
        low = [index for index in active if demands[index] <= share]
        if not low:
            for index in active:
                allocation[index] = share
            remaining = 0.0
            break
        for index in low:
            allocation[index] = demands[index]
            remaining -= demands[index]
            active.remove(index)
    return allocation


def percentile_nearest_rank(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, ceil(fraction * len(ordered)) - 1)]


class MixedServiceScheduler:
    """Non-preemptive FCFS Prefill plus round-robin cached Decode tokens."""

    def __init__(
        self,
        requests: list[RequestSpec],
        policy: Policy,
        prefill_cost: PhaseCost,
        decode_cost: Callable[[Literal["P", "D"], int], PhaseCost],
        *,
        dram_bytes_per_cycle: float = 128.0,
        dram_policy: Literal["fair", "prefill_priority"] = "fair",
        borrow_max_output_tokens: int | None = None,
        p_static_power_w: float = 0.0,
        d_static_power_w: float = 0.0,
        frequency_hz: float = FREQUENCY_HZ,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy: {policy}")
        if dram_policy not in {"fair", "prefill_priority"}:
            raise ValueError(f"unknown DRAM policy: {dram_policy}")
        if borrow_max_output_tokens is not None and borrow_max_output_tokens < 1:
            raise ValueError("P-borrow Lout guard must be positive")
        if not requests or len({request.request_id for request in requests}) != len(requests):
            raise ValueError("requests must be non-empty with unique IDs")
        self.requests = [RequestState(spec) for spec in requests]
        self.by_id = {request.spec.request_id: request for request in self.requests}
        self.policy = policy
        self.prefill_cost = prefill_cost
        self.decode_cost = decode_cost
        self.dram_bpc = float(dram_bytes_per_cycle)
        self.dram_policy = dram_policy
        self.borrow_max_output_tokens = borrow_max_output_tokens
        self.p_static_power_w = p_static_power_w
        self.d_static_power_w = d_static_power_w
        self.frequency_hz = frequency_hz
        self.time = 0.0
        self.running: dict[str, RunningPhase] = {}
        self.rr_cursor = {"P": 0, "D": 0}
        self.events: list[dict[str, object]] = []
        self.stats = ServiceStats()

    def _eligible_decode(self, resource: Literal["P", "D"]) -> RequestState | None:
        excluded = {job.request_id for job in self.running.values()}
        count = len(self.requests)
        start = self.rr_cursor[resource]
        for offset in range(count):
            index = (start + offset) % count
            request = self.requests[index]
            if request.spec.arrival_cycle > self.time or request.prefill_end_cycle is None:
                continue
            if request.spec.request_id in excluded:
                continue
            if (
                resource == "P"
                and self.borrow_max_output_tokens is not None
                and request.spec.output_tokens > self.borrow_max_output_tokens
            ):
                continue
            if request.decode_steps_done >= request.spec.output_tokens - 1:
                continue
            self.rr_cursor[resource] = (index + 1) % count
            return request
        return None

    def _start_prefill(self, request: RequestState) -> None:
        request.prefill_start_cycle = self.time
        self.running["P"] = RunningPhase(
            request.spec.request_id, "prefill", "P", self.prefill_cost, self.time
        )

    def _start_decode(self, request: RequestState, resource: Literal["P", "D"]) -> None:
        cost = self.decode_cost(resource, request.history_tokens)
        self.running[resource] = RunningPhase(
            request.spec.request_id,
            "decode",
            resource,
            cost,
            self.time,
            history_tokens=request.history_tokens,
            token_index=request.decode_steps_done,
        )

    def _dispatch(self) -> None:
        # Prefill has FCFS priority on P.  D gets first choice of Decode so the
        # borrow policy does not displace the energy-efficient D-tree path.
        if "P" not in self.running:
            pending = [
                request for request in self.requests
                if request.spec.arrival_cycle <= self.time
                and request.prefill_start_cycle is None
            ]
            if pending:
                self._start_prefill(min(pending, key=lambda request: (
                    request.spec.arrival_cycle, request.spec.request_id
                )))
        if self.policy != "p_only" and "D" not in self.running:
            request = self._eligible_decode("D")
            if request is not None:
                self._start_decode(request, "D")
        if self.policy != "fixed_pd" and "P" not in self.running:
            request = self._eligible_decode("P")
            if request is not None:
                self._start_decode(request, "P")

    def _next_arrival(self) -> float | None:
        future = [
            float(request.spec.arrival_cycle) for request in self.requests
            if request.spec.arrival_cycle > self.time and request.completion_cycle is None
        ]
        return min(future) if future else None

    def _finish(self, job: RunningPhase) -> None:
        request = self.by_id[job.request_id]
        duration = self.time - job.start_cycle
        self.events.append({
            "request_id": job.request_id,
            "phase": job.phase,
            "resource": job.resource,
            "token_index": job.token_index,
            "history_tokens": job.history_tokens,
            "start_cycle": job.start_cycle,
            "end_cycle": self.time,
            "cycles": duration,
            "standalone_cycles": job.cost.cycles,
            "dram_bytes": job.cost.dram_bytes,
            "dynamic_energy_j": job.cost.dynamic_energy_j,
            "average_dram_bytes_per_cycle": job.cost.dram_bytes / duration,
        })
        self.stats.dynamic_energy_j += job.cost.dynamic_energy_j
        self.stats.dram_bytes += job.cost.dram_bytes
        if job.resource == "P":
            self.stats.p_busy_cycles += duration
        else:
            self.stats.d_busy_cycles += duration
        del self.running[job.resource]
        if job.phase == "prefill":
            request.prefill_end_cycle = self.time
            if request.spec.output_tokens == 1:
                request.completion_cycle = self.time
            return
        request.decode_steps_done += 1
        request.history_tokens += 1
        request.decode_completion_cycles.append(self.time)
        if request.decode_steps_done == request.spec.output_tokens - 1:
            request.completion_cycle = self.time

    def run(self) -> dict[str, object]:
        while any(request.completion_cycle is None for request in self.requests):
            self._dispatch()
            if not self.running:
                arrival = self._next_arrival()
                if arrival is None:
                    raise RuntimeError("mixed-service deadlock: no running phase or future arrival")
                self.time = arrival
                continue
            jobs = list(self.running.values())
            costs = [job.cost for job in jobs]
            if self.dram_policy == "fair":
                allocations = allocate_dram(costs, self.dram_bpc)
            else:
                # Prefill receives its standalone average demand first.  Decode
                # shares only the remainder; this protects TTFT without creating
                # additional DRAM bandwidth or preempting an active token.
                allocations = [0.0] * len(jobs)
                remaining = self.dram_bpc
                for index, job in enumerate(jobs):
                    if job.phase == "prefill":
                        demand = job.cost.dram_bytes / job.cost.cycles
                        allocations[index] = min(demand, remaining)
                        remaining -= allocations[index]
                decode_indices = [index for index, job in enumerate(jobs) if job.phase == "decode"]
                decode_allocations = allocate_dram(
                    [costs[index] for index in decode_indices], remaining
                )
                for index, allocation in zip(decode_indices, decode_allocations, strict=True):
                    allocations[index] = allocation
            rates = []
            for job, allocation in zip(jobs, allocations, strict=True):
                demand = job.cost.dram_bytes / job.cost.cycles
                rates.append(1.0 if demand == 0 else min(1.0, allocation / demand))
            completion_dt = min(
                job.remaining_cycles / rate if rate > 0 else float("inf")
                for job, rate in zip(jobs, rates, strict=True)
            )
            arrival = self._next_arrival()
            arrival_dt = arrival - self.time if arrival is not None else float("inf")
            delta = min(completion_dt, arrival_dt)
            if delta <= 0:
                raise RuntimeError(f"non-positive event advance at cycle {self.time}")
            allocated = sum(allocations)
            self.stats.dram_peak_allocated_bytes_per_cycle = max(
                self.stats.dram_peak_allocated_bytes_per_cycle, allocated
            )
            self.stats.dram_allocated_cycle_equivalent += allocated * delta / self.dram_bpc
            if sum(job.cost.dram_bytes / job.cost.cycles for job in jobs) > self.dram_bpc:
                self.stats.dram_contention_cycles += delta
            for job, allocation, rate in zip(jobs, allocations, rates, strict=True):
                job.remaining_cycles = max(0.0, job.remaining_cycles - rate * delta)
                job.remaining_dram_bytes = max(
                    0.0, job.remaining_dram_bytes - allocation * delta
                )
            self.time += delta
            completed = [
                job for job in jobs
                if job.remaining_cycles <= 1e-6 * max(1.0, job.cost.cycles)
            ]
            if not completed and completion_dt <= arrival_dt:
                raise RuntimeError("completion event did not complete a phase")
            for job in sorted(completed, key=lambda item: item.resource):
                self._finish(job)

        makespan = self.time
        total_static_energy = (
            (self.p_static_power_w + self.d_static_power_w) * makespan / self.frequency_hz
        )
        total_energy = self.stats.dynamic_energy_j + total_static_energy
        request_rows = []
        all_tpot_cycles = []
        for request in self.requests:
            assert request.prefill_start_cycle is not None
            assert request.prefill_end_cycle is not None
            assert request.completion_cycle is not None
            intervals = []
            previous = request.prefill_end_cycle
            for completion in request.decode_completion_cycles:
                intervals.append(completion - previous)
                previous = completion
            all_tpot_cycles.extend(intervals)
            request_rows.append({
                **asdict(request.spec),
                "prefill_start_cycle": request.prefill_start_cycle,
                "prefill_end_cycle": request.prefill_end_cycle,
                "prefill_queue_cycles": request.prefill_start_cycle - request.spec.arrival_cycle,
                "ttft_cycles": request.prefill_end_cycle - request.spec.arrival_cycle,
                "cached_decode_steps": request.decode_steps_done,
                "final_history_tokens": request.history_tokens,
                "completion_cycle": request.completion_cycle,
                "end_to_end_cycles": request.completion_cycle - request.spec.arrival_cycle,
                "average_tpot_cycles": mean(intervals) if intervals else 0.0,
                "p95_tpot_cycles": percentile_nearest_rank(intervals, 0.95),
            })
        output_tokens = sum(request.spec.batch * request.spec.output_tokens for request in self.requests)
        makespan_s = makespan / self.frequency_hz
        return {
            "policy": self.policy,
            "requests": request_rows,
            "events": self.events,
            "makespan_cycles": makespan,
            "makespan_s_at_500mhz": makespan_s,
            "output_tokens": output_tokens,
            "cached_decode_steps": sum(request.decode_steps_done for request in self.requests),
            "aggregate_output_tokens_per_second": output_tokens / makespan_s,
            "average_tpot_cycles": mean(all_tpot_cycles) if all_tpot_cycles else 0.0,
            "p95_tpot_cycles": percentile_nearest_rank(all_tpot_cycles, 0.95),
            "average_tpot_s_at_500mhz": mean(all_tpot_cycles) / self.frequency_hz if all_tpot_cycles else 0.0,
            "p95_tpot_s_at_500mhz": percentile_nearest_rank(all_tpot_cycles, 0.95) / self.frequency_hz,
            "p95_ttft_cycles": percentile_nearest_rank([row["ttft_cycles"] for row in request_rows], 0.95),
            "p95_end_to_end_cycles": percentile_nearest_rank([row["end_to_end_cycles"] for row in request_rows], 0.95),
            "p_busy_cycles": self.stats.p_busy_cycles,
            "d_busy_cycles": self.stats.d_busy_cycles,
            "p_idle_cycles": makespan - self.stats.p_busy_cycles,
            "d_idle_cycles": makespan - self.stats.d_busy_cycles,
            "p_utilization": self.stats.p_busy_cycles / makespan,
            "d_utilization": self.stats.d_busy_cycles / makespan,
            "dram_total_bytes": self.stats.dram_bytes,
            "dram_utilization": self.stats.dram_allocated_cycle_equivalent / makespan,
            "dram_contention_cycles": self.stats.dram_contention_cycles,
            "dram_peak_allocated_bytes_per_cycle": self.stats.dram_peak_allocated_bytes_per_cycle,
            "dynamic_energy_j": self.stats.dynamic_energy_j,
            "static_energy_j": total_static_energy,
            "energy_j": total_energy,
            "energy_per_output_token_j": total_energy / output_tokens,
            "edp_j_s": total_energy * makespan_s,
            "dram_policy": self.dram_policy,
            "borrow_max_output_tokens": self.borrow_max_output_tokens,
            "model": "token/phase events with fair or Prefill-priority shared-DRAM fluid throttling",
        }
