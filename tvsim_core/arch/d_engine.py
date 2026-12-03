"""D engine: MAC-tree GEMV resource for the PD-separated organization.

Design freeze (process/p16_pd_design_freeze.md, profile dram3d_stack_pd):
each core carries one D engine next to the systolic P engine — a MAC tree
of ``mac_lanes`` MAC/cycle with no systolic fill/drain. Input occupancy is
ceil(macs / mac_lanes) cycles; pipeline latency determines result visibility
but does not block later tasks. P and D of the same core are independent
resources and may serve different operators concurrently (PD concurrency
ON); shared structures (scratchpad / DRAM channels) keep their existing
contention models — the D engine itself is compute-only.

The event idiom follows ``tvsim_core/arch/streaming_mac.py``: a FIFO with finite
depth exerts backpressure via credit tokens. Independent tasks overlap in
the tree pipeline, while completion tokens preserve task dependencies.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from tvsim_core.engine.event import Accepted, Event, EventPriority, Retry


@dataclass(frozen=True)
class DEngineTask:
    """One MAC-tree job: ``macs`` multiply-accumulates of one GEMV slice."""

    request_id: str
    macs: int
    completion_token: str | None = None
    produce_completion_token: bool = True

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.macs <= 0:
            raise ValueError("macs must be positive")

    def token(self, owner: str) -> str:
        return self.completion_token or f"{owner}:{self.request_id}"


class DEngine:
    """Backpressured MAC-tree resource with II=1 beat-level pipelining.

    A task occupies the multiplier/reduction input for ceil(macs/mac_lanes)
    cycles. Its result becomes visible after pipeline_latency_cycles more,
    while later independent tasks can already occupy the input stages.
    """

    def __init__(
        self,
        name: str,
        *,
        mac_lanes: int,
        cycle_ps: int,
        pipeline_latency_cycles: int,
        queue_depth: int,
    ) -> None:
        if not name:
            raise ValueError("name must not be empty")
        if min(mac_lanes, cycle_ps, queue_depth) <= 0:
            raise ValueError("mac_lanes, cycle_ps and queue_depth must be positive")
        if pipeline_latency_cycles < 0:
            raise ValueError("pipeline_latency_cycles must be non-negative")
        self.name = name
        self.mac_lanes = mac_lanes
        self.cycle_ps = cycle_ps
        self.pipeline_latency_cycles = pipeline_latency_cycles
        self.queue_depth = queue_depth
        self._queue: deque[DEngineTask] = deque()
        self._inflight: dict[str, DEngineTask] = {}
        self._next_issue_ps = 0
        self._dispatch_scheduled = False
        self._credit_waiters: deque[str] = deque()
        self._credit_sequence = 0
        self.busy_ps = 0
        self.completed_tasks = 0
        self.processed_macs = 0
        self.queue_stalls = 0
        self.max_queue_occupancy = 0

    def issue_ps(self, macs: int) -> int:
        """Input-stage occupancy, excluding overlappable pipeline latency."""
        return math.ceil(macs / self.mac_lanes) * self.cycle_ps

    def service_ps(self, macs: int) -> int:
        """Single-task latency: input occupancy plus pipeline latency."""
        return self.issue_ps(macs) + self.pipeline_latency_cycles * self.cycle_ps

    @property
    def is_idle(self) -> bool:
        return not self._inflight and not self._queue

    @property
    def queue_occupancy(self) -> int:
        return len(self._queue)

    def try_accept(self, task: DEngineTask, now_ps: int, kernel: Any):
        if not isinstance(task, DEngineTask):
            raise TypeError("DEngine accepts DEngineTask objects")
        if now_ps < kernel.now_ps:
            raise ValueError("cannot accept a task in the past")
        if len(self._queue) >= self.queue_depth:
            self.queue_stalls += 1
            blocker = f"{self.name}.queue_credit.{self._credit_sequence}"
            self._credit_sequence += 1
            kernel.token(blocker)
            self._credit_waiters.append(blocker)
            return Retry("d_engine_queue_full", blocker, self.name)
        self._queue.append(task)
        self.max_queue_occupancy = max(self.max_queue_occupancy, len(self._queue))
        self._schedule_dispatch(kernel)
        return Accepted(task.token(self.name))

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind == "dispatch":
            self._dispatch_scheduled = False
            self._dispatch(kernel)
        elif event.kind == "complete":
            self._complete(event, kernel)
        else:
            raise ValueError(f"{self.name}: unknown event {event.kind}")

    def _schedule_dispatch(self, kernel: Any) -> None:
        if self._dispatch_scheduled or not self._queue:
            return
        self._dispatch_scheduled = True
        kernel.schedule(
            max(kernel.now_ps, self._next_issue_ps), self.name, "dispatch",
            priority=EventPriority.DISPATCH,
        )

    def _dispatch(self, kernel: Any) -> None:
        if not self._queue:
            return
        task = self._queue.popleft()
        token = task.token(self.name)
        self._inflight[token] = task
        self._release_queue_credit(kernel)
        issue_ps = self.issue_ps(task.macs)
        self.busy_ps += issue_ps
        self._next_issue_ps = kernel.now_ps + issue_ps
        kernel.schedule(
            kernel.now_ps + issue_ps + self.pipeline_latency_cycles * self.cycle_ps,
            self.name,
            "complete",
            payload=token,
            priority=EventPriority.COMPLETION,
        )
        self._schedule_dispatch(kernel)

    def _complete(self, event: Event, kernel: Any) -> None:
        task = self._inflight.pop(event.payload, None)
        if task is None:
            raise RuntimeError(f"{self.name}: completion without an inflight task")
        self.completed_tasks += 1
        self.processed_macs += task.macs
        if task.produce_completion_token:
            kernel.produce_token(task.token(self.name))

    def _release_queue_credit(self, kernel: Any) -> None:
        if not self._credit_waiters:
            return
        blocker = self._credit_waiters.popleft()
        if not kernel.token(blocker).ready:
            kernel.produce_ephemeral_token(blocker)

    def snapshot(self) -> dict[str, Any]:
        active = next(iter(self._inflight.values()), None)
        return {
            "mac_lanes": self.mac_lanes,
            "cycle_ps": self.cycle_ps,
            "pipeline_latency_cycles": self.pipeline_latency_cycles,
            "queue_occupancy": len(self._queue),
            "inflight_tasks": len(self._inflight),
            "active_task": None if active is None else active.request_id,
            "completed_tasks": self.completed_tasks,
            "processed_macs": self.processed_macs,
            "busy_ps": self.busy_ps,
            "queue_stalls": self.queue_stalls,
            "max_queue_occupancy": self.max_queue_occupancy,
        }
