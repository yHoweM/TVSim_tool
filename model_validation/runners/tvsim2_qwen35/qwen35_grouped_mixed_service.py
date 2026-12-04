"""P98 fixed-P/D mixed service with equal-history grouped Decode steps."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from statistics import mean
from typing import Callable

from model_validation.runners.tvsim2_qwen35.qwen35_mixed_service import (
    PhaseCost,
    RequestSpec,
    RequestState,
    RunningPhase,
    ServiceStats,
    allocate_dram,
    percentile_nearest_rank,
)
from tvsim_core.targets.qwen35 import FREQUENCY_HZ


@dataclass(frozen=True, slots=True)
class GroupedPhaseCost:
    cycles: float
    dram_bytes: float
    dynamic_energy_j: float
    padded_macs: float

    def __post_init__(self) -> None:
        if self.cycles <= 0 or min(self.dram_bytes, self.dynamic_energy_j, self.padded_macs) < 0:
            raise ValueError("group cycles must be positive and traffic/energy/MACs non-negative")


@dataclass(slots=True)
class RunningGroup:
    request_ids: list[str]
    cost: GroupedPhaseCost
    start_cycle: float
    history_tokens: int
    token_index: int
    remaining_cycles: float = 0.0
    remaining_dram_bytes: float = 0.0
    request_histories: list[int] | None = None
    request_token_indices: list[int] | None = None

    def __post_init__(self) -> None:
        self.remaining_cycles = self.cost.cycles
        self.remaining_dram_bytes = self.cost.dram_bytes
        if self.request_histories is None:
            self.request_histories = [self.history_tokens]
        if self.request_token_indices is None:
            self.request_token_indices = [self.token_index]


class GroupedMixedServiceScheduler:
    def __init__(
        self,
        requests: list[RequestSpec],
        prefill_cost: PhaseCost,
        decode_cost: Callable[[int, int], GroupedPhaseCost],
        *,
        max_group_size: int,
        formation_timeout_cycles: float,
        variable_decode_cost: Callable[[tuple[int, int]], GroupedPhaseCost | None] | None = None,
        dram_bytes_per_cycle: float = 128.0,
        p_static_power_w: float = 0.0,
        d_static_power_w: float = 0.0,
        frequency_hz: float = FREQUENCY_HZ,
    ) -> None:
        if not requests or len({request.request_id for request in requests}) != len(requests):
            raise ValueError("requests must be non-empty with unique IDs")
        if max_group_size not in {1, 2, 4} or formation_timeout_cycles < 0:
            raise ValueError("invalid group cap or formation timeout")
        if variable_decode_cost is not None and (max_group_size != 2 or formation_timeout_cycles != 0):
            raise ValueError("anchored variable-history grouping requires G2 and zero formation timeout")
        if dram_bytes_per_cycle <= 0:
            raise ValueError("DRAM capacity must be positive")
        self.requests = [RequestState(spec) for spec in requests]
        self.by_id = {request.spec.request_id: request for request in self.requests}
        self.prefill_cost = prefill_cost
        self.decode_cost = decode_cost
        self.variable_decode_cost = variable_decode_cost
        self.max_group_size = max_group_size
        self.timeout = float(formation_timeout_cycles)
        self.dram_bpc = float(dram_bytes_per_cycle)
        self.p_static_power_w = p_static_power_w
        self.d_static_power_w = d_static_power_w
        self.frequency_hz = frequency_hz
        self.time = 0.0
        self.rr_cursor = 0
        self.prefill: RunningPhase | None = None
        self.group: RunningGroup | None = None
        self.events: list[dict[str, object]] = []
        self.stats = ServiceStats()

    def _dispatch_prefill(self) -> None:
        if self.prefill is not None:
            return
        pending = [
            request for request in self.requests
            if request.spec.arrival_cycle <= self.time and request.prefill_start_cycle is None
        ]
        if not pending:
            return
        request = min(pending, key=lambda item: (item.spec.arrival_cycle, item.spec.request_id))
        request.prefill_start_cycle = self.time
        self.prefill = RunningPhase(
            request.spec.request_id, "prefill", "P", self.prefill_cost, self.time
        )

    @staticmethod
    def _ready_cycle(request: RequestState) -> float:
        if request.decode_completion_cycles:
            return request.decode_completion_cycles[-1]
        assert request.prefill_end_cycle is not None
        return request.prefill_end_cycle

    def _eligible_buckets(self) -> dict[int, list[RequestState]]:
        buckets: dict[int, list[RequestState]] = {}
        for request in self.requests:
            if request.spec.arrival_cycle > self.time or request.prefill_end_cycle is None:
                continue
            if request.decode_steps_done >= request.spec.output_tokens - 1:
                continue
            buckets.setdefault(request.history_tokens, []).append(request)
        for bucket in buckets.values():
            bucket.sort(key=lambda item: (self._ready_cycle(item), item.spec.request_id))
        return buckets

    def _eligible_single(self) -> RequestState | None:
        count = len(self.requests)
        for offset in range(count):
            index = (self.rr_cursor + offset) % count
            request = self.requests[index]
            if request.spec.arrival_cycle > self.time or request.prefill_end_cycle is None:
                continue
            if request.decode_steps_done >= request.spec.output_tokens - 1:
                continue
            self.rr_cursor = (index + 1) % count
            return request
        return None

    def _start_group(self, members: list[RequestState], cost: GroupedPhaseCost) -> None:
        histories = [member.history_tokens for member in members]
        token_indices = [member.decode_steps_done for member in members]
        if self.variable_decode_cost is None:
            if len(set(histories)) != 1 or len(set(token_indices)) != 1:
                raise RuntimeError("equal-history group has inconsistent histories or token indices")
        primary = max(range(len(members)), key=lambda index: histories[index])
        self.group = RunningGroup(
            [member.spec.request_id for member in members],
            cost,
            self.time,
            histories[primary],
            token_indices[primary],
            request_histories=histories,
            request_token_indices=token_indices,
        )

    def _dispatch_variable_group(self) -> None:
        eligible = [
            request for request in self.requests
            if request.spec.arrival_cycle <= self.time
            and request.prefill_end_cycle is not None
            and request.decode_steps_done < request.spec.output_tokens - 1
        ]
        eligible.sort(key=lambda item: (self._ready_cycle(item), item.spec.request_id))
        candidates = []
        for pair in combinations(eligible, 2):
            members = sorted(pair, key=lambda item: (item.history_tokens, item.spec.request_id))
            histories = (members[0].history_tokens, members[1].history_tokens)
            assert self.variable_decode_cost is not None
            cost = self.variable_decode_cost(histories)
            if cost is not None:
                candidates.append((
                    min(self._ready_cycle(member) for member in members),
                    tuple(member.spec.request_id for member in members),
                    members,
                    cost,
                ))
        if candidates:
            _, _, members, cost = min(candidates, key=lambda item: (item[0], item[1]))
            self._start_group(members, cost)
            return
        request = self._eligible_single()
        if request is not None:
            self._start_group(
                [request], self.decode_cost(1, request.history_tokens)
            )

    def _dispatch_group(self) -> None:
        if self.group is not None:
            return
        if self.variable_decode_cost is not None:
            self._dispatch_variable_group()
            return
        if self.max_group_size == 1:
            request = self._eligible_single()
            if request is None:
                return
            history = request.history_tokens
            bucket = [request]
        else:
            candidates = []
            for history, bucket in self._eligible_buckets().items():
                oldest_ready = self._ready_cycle(bucket[0])
                if len(bucket) >= self.max_group_size or self.time + 1e-9 >= oldest_ready + self.timeout:
                    candidates.append((oldest_ready, bucket[0].spec.request_id, history, bucket))
            if not candidates:
                return
            _, _, history, bucket = min(candidates, key=lambda item: (item[0], item[1]))
        available = min(len(bucket), self.max_group_size)
        group_size = max(size for size in (1, 2, 4) if size <= available)
        members = bucket[:group_size]
        cost = self.decode_cost(group_size, history)
        self._start_group(members, cost)

    def _next_arrival(self) -> float | None:
        future = [
            float(request.spec.arrival_cycle) for request in self.requests
            if request.spec.arrival_cycle > self.time and request.completion_cycle is None
        ]
        return min(future) if future else None

    def _formation_deadline(self) -> float | None:
        if self.group is not None or self.variable_decode_cost is not None:
            return None
        deadlines = []
        for bucket in self._eligible_buckets().values():
            deadlines.append(self._ready_cycle(bucket[0]) + self.timeout)
        return min(deadlines) if deadlines else None

    def _finish_prefill(self) -> None:
        job = self.prefill
        assert job is not None
        request = self.by_id[job.request_id]
        duration = self.time - job.start_cycle
        self.events.append({
            "request_id": job.request_id,
            "phase": "prefill",
            "resource": "P",
            "start_cycle": job.start_cycle,
            "end_cycle": self.time,
            "cycles": duration,
            "standalone_cycles": job.cost.cycles,
            "dram_bytes": job.cost.dram_bytes,
            "dynamic_energy_j": job.cost.dynamic_energy_j,
        })
        self.stats.dynamic_energy_j += job.cost.dynamic_energy_j
        self.stats.dram_bytes += job.cost.dram_bytes
        self.stats.p_busy_cycles += duration
        request.prefill_end_cycle = self.time
        if request.spec.output_tokens == 1:
            request.completion_cycle = self.time
        self.prefill = None

    def _finish_group(self) -> None:
        job = self.group
        assert job is not None
        duration = self.time - job.start_cycle
        self.events.append({
            "request_ids": list(job.request_ids),
            "group_size": len(job.request_ids),
            "phase": "decode",
            "resource": "D",
            "history_tokens": job.history_tokens,
            "token_index": job.token_index,
            "request_histories": list(job.request_histories),
            "request_token_indices": list(job.request_token_indices),
            "start_cycle": job.start_cycle,
            "end_cycle": self.time,
            "cycles": duration,
            "standalone_cycles": job.cost.cycles,
            "dram_bytes": job.cost.dram_bytes,
            "dynamic_energy_j": job.cost.dynamic_energy_j,
            "padded_macs": job.cost.padded_macs,
        })
        self.stats.dynamic_energy_j += job.cost.dynamic_energy_j
        self.stats.dram_bytes += job.cost.dram_bytes
        self.stats.d_busy_cycles += duration
        for request_id in job.request_ids:
            request = self.by_id[request_id]
            request.decode_steps_done += 1
            request.history_tokens += 1
            request.decode_completion_cycles.append(self.time)
            if request.decode_steps_done == request.spec.output_tokens - 1:
                request.completion_cycle = self.time
        self.group = None

    def run(self) -> dict[str, object]:
        while any(request.completion_cycle is None for request in self.requests):
            self._dispatch_prefill()
            self._dispatch_group()
            if self.prefill is None and self.group is None:
                candidates = [value for value in (self._next_arrival(), self._formation_deadline()) if value is not None]
                future = [value for value in candidates if value > self.time + 1e-9]
                if not future:
                    raise RuntimeError("grouped mixed-service deadlock while idle")
                self.time = min(future)
                continue
            jobs = [job for job in (self.prefill, self.group) if job is not None]
            costs = [job.cost for job in jobs]
            if self.prefill is None:
                allocations = allocate_dram(costs, self.dram_bpc)
            else:
                allocations = [0.0] * len(jobs)
                prefill_demand = self.prefill.cost.dram_bytes / self.prefill.cost.cycles
                allocations[0] = min(prefill_demand, self.dram_bpc)
                if self.group is not None:
                    decode_demand = self.group.cost.dram_bytes / self.group.cost.cycles
                    allocations[1] = min(decode_demand, self.dram_bpc - allocations[0])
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
            deadline = self._formation_deadline()
            formation_dt = deadline - self.time if deadline is not None else float("inf")
            delta = min(completion_dt, arrival_dt, formation_dt)
            if delta <= 0:
                raise RuntimeError(f"non-positive grouped service advance at {self.time}")
            allocated = sum(allocations)
            self.stats.dram_peak_allocated_bytes_per_cycle = max(
                self.stats.dram_peak_allocated_bytes_per_cycle, allocated
            )
            self.stats.dram_allocated_cycle_equivalent += allocated * delta / self.dram_bpc
            if sum(job.cost.dram_bytes / job.cost.cycles for job in jobs) > self.dram_bpc:
                self.stats.dram_contention_cycles += delta
            for job, allocation, rate in zip(jobs, allocations, rates, strict=True):
                job.remaining_cycles = max(0.0, job.remaining_cycles - rate * delta)
                job.remaining_dram_bytes = max(0.0, job.remaining_dram_bytes - allocation * delta)
            self.time += delta
            prefill_done = self.prefill is not None and self.prefill.remaining_cycles <= 1e-6 * max(1.0, self.prefill.cost.cycles)
            group_done = self.group is not None and self.group.remaining_cycles <= 1e-6 * max(1.0, self.group.cost.cycles)
            if prefill_done:
                self._finish_prefill()
            if group_done:
                self._finish_group()
        makespan = self.time
        total_static_energy = (
            self.p_static_power_w + self.d_static_power_w
        ) * makespan / self.frequency_hz
        request_rows = []
        all_tpot = []
        for request in self.requests:
            assert request.prefill_start_cycle is not None
            assert request.prefill_end_cycle is not None
            assert request.completion_cycle is not None
            intervals = []
            previous = request.prefill_end_cycle
            for completion in request.decode_completion_cycles:
                intervals.append(completion - previous)
                previous = completion
            all_tpot.extend(intervals)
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
        decode_events = [event for event in self.events if event["phase"] == "decode"]
        grouped_requests = sum(event["group_size"] for event in decode_events)
        padded_macs = sum(event["padded_macs"] for event in decode_events)
        makespan_s = makespan / self.frequency_hz
        peak_macs_per_cycle = 16 * 16 * 64
        return {
            "max_group_size": self.max_group_size,
            "formation_timeout_cycles": self.timeout,
            "requests": request_rows,
            "events": self.events,
            "makespan_cycles": makespan,
            "makespan_s_at_500mhz": makespan_s,
            "output_tokens": output_tokens,
            "cached_decode_steps": sum(request.decode_steps_done for request in self.requests),
            "aggregate_output_tokens_per_second": output_tokens / makespan_s,
            "average_tpot_cycles": mean(all_tpot) if all_tpot else 0.0,
            "p95_tpot_cycles": percentile_nearest_rank(all_tpot, 0.95),
            "average_tpot_s_at_500mhz": mean(all_tpot) / self.frequency_hz if all_tpot else 0.0,
            "p95_tpot_s_at_500mhz": percentile_nearest_rank(all_tpot, 0.95) / self.frequency_hz,
            "p95_ttft_cycles": percentile_nearest_rank([row["ttft_cycles"] for row in request_rows], 0.95),
            "p95_end_to_end_cycles": percentile_nearest_rank([row["end_to_end_cycles"] for row in request_rows], 0.95),
            "p_busy_cycles": self.stats.p_busy_cycles,
            "d_busy_cycles": self.stats.d_busy_cycles,
            "p_idle_cycles": makespan - self.stats.p_busy_cycles,
            "d_idle_cycles": makespan - self.stats.d_busy_cycles,
            "p_phase_utilization": self.stats.p_busy_cycles / makespan,
            "d_phase_utilization": self.stats.d_busy_cycles / makespan,
            "d_busy_dtree_mac_utilization": padded_macs / (self.stats.d_busy_cycles * peak_macs_per_cycle),
            "integrated_dtree_mac_utilization": padded_macs / (makespan * peak_macs_per_cycle),
            "decode_group_count": len(decode_events),
            "average_decode_group_size": grouped_requests / len(decode_events),
            "dram_total_bytes": self.stats.dram_bytes,
            "dram_utilization": self.stats.dram_allocated_cycle_equivalent / makespan,
            "dram_contention_cycles": self.stats.dram_contention_cycles,
            "dram_peak_allocated_bytes_per_cycle": self.stats.dram_peak_allocated_bytes_per_cycle,
            "dynamic_energy_j": self.stats.dynamic_energy_j,
            "static_energy_j": total_static_energy,
            "energy_j": self.stats.dynamic_energy_j + total_static_energy,
            "energy_per_output_token_j": (self.stats.dynamic_energy_j + total_static_energy) / output_tokens,
            "edp_j_s": (self.stats.dynamic_energy_j + total_static_energy) * makespan_s,
            "dram_policy": "prefill_priority",
            "model": (
                "P4 Prefill plus exact-anchor variable-history G2 with G1 fallback and fluid shared-DRAM throttling"
                if self.variable_decode_cost is not None else
                "P4 Prefill plus equal-history non-preemptive G1/G2/G4 Decode groups with fluid shared-DRAM throttling"
            ),
        }
