"""Backpressured streaming multiply-accumulate resource."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from tvsim_core.engine.event import Accepted, Event, EventPriority, Retry


@dataclass(frozen=True)
class StreamingMacRequest:
    """One streamed group of weights consumed by a vector MAC array."""

    request_id: str
    weight_elements: int
    completion_token: str | None = None
    completion_target: str | None = None
    completion_kind: str = "streaming_mac_complete"
    completion_payload: Any = field(default=None, compare=False, repr=False)
    produce_completion_token: bool = True

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.weight_elements <= 0:
            raise ValueError("weight_elements must be positive")

    def token(self, owner: str) -> str:
        return self.completion_token or f"{owner}:{self.request_id}"


@dataclass(frozen=True)
class StreamingMacCompletion:
    request: StreamingMacRequest


class StreamingMac:
    """A vector MAC array fed through a finite beat FIFO.

    Each request contains the weight elements delivered by one physical bus
    beat. The array consumes at most ``pe_count`` elements per clock cycle.
    Requests wait in a finite FIFO and therefore exert backpressure when the
    memory port outruns the MAC array.
    """

    def __init__(
        self,
        name: str,
        *,
        pe_count: int,
        cycle_ps: int,
        fifo_depth: int,
    ) -> None:
        if not name:
            raise ValueError("name must not be empty")
        if pe_count <= 0 or cycle_ps <= 0 or fifo_depth <= 0:
            raise ValueError("pe_count, cycle_ps and fifo_depth must be positive")
        self.name = name
        self.pe_count = pe_count
        self.cycle_ps = cycle_ps
        self.fifo_depth = fifo_depth
        self._queue: deque[StreamingMacRequest] = deque()
        self._active: StreamingMacRequest | None = None
        self._dispatch_scheduled = False
        self._credit_waiters: deque[str] = deque()
        self._credit_sequence = 0
        self.completed_requests = 0
        self.processed_weight_elements = 0
        self.busy_ps = 0
        self.queue_stalls = 0
        self.max_queue_occupancy = 0

    @property
    def is_idle(self) -> bool:
        return self._active is None and not self._queue

    @property
    def queue_occupancy(self) -> int:
        return len(self._queue)

    def try_accept(self, request: StreamingMacRequest, now_ps: int, kernel: Any):
        if not isinstance(request, StreamingMacRequest):
            raise TypeError("StreamingMac accepts StreamingMacRequest objects")
        if now_ps < kernel.now_ps:
            raise ValueError("cannot accept a request in the past")
        if len(self._queue) >= self.fifo_depth:
            self.queue_stalls += 1
            blocker = f"{self.name}.fifo_credit.{self._credit_sequence}"
            self._credit_sequence += 1
            kernel.token(blocker)
            self._credit_waiters.append(blocker)
            return Retry("streaming_mac_fifo_full", blocker, self.name)

        self._queue.append(request)
        self.max_queue_occupancy = max(self.max_queue_occupancy, len(self._queue))
        self._schedule_dispatch(kernel)
        return Accepted(request.token(self.name))

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind == "dispatch":
            self._dispatch_scheduled = False
            self._dispatch(kernel)
        elif event.kind == "complete":
            self._complete(kernel)
        else:
            raise ValueError(f"{self.name}: unknown event {event.kind}")

    def _schedule_dispatch(self, kernel: Any) -> None:
        if self._dispatch_scheduled or self._active is not None or not self._queue:
            return
        self._dispatch_scheduled = True
        kernel.schedule(
            kernel.now_ps,
            self.name,
            "dispatch",
            priority=EventPriority.DISPATCH,
        )

    def _dispatch(self, kernel: Any) -> None:
        if self._active is not None or not self._queue:
            return
        request = self._queue.popleft()
        self._active = request
        self._release_fifo_credit(kernel)
        cycles = math.ceil(request.weight_elements / self.pe_count)
        service_ps = cycles * self.cycle_ps
        self.busy_ps += service_ps
        kernel.schedule(
            kernel.now_ps + service_ps,
            self.name,
            "complete",
            priority=EventPriority.COMPLETION,
        )

    def _complete(self, kernel: Any) -> None:
        request = self._active
        if request is None:
            raise RuntimeError(f"{self.name}: completion without an active request")
        self._active = None
        self.completed_requests += 1
        self.processed_weight_elements += request.weight_elements
        if request.produce_completion_token:
            kernel.produce_token(request.token(self.name), request.completion_payload)
        if request.completion_target is not None:
            kernel.schedule(
                kernel.now_ps,
                request.completion_target,
                request.completion_kind,
                StreamingMacCompletion(request),
                priority=EventPriority.COMPLETION,
            )
        self._schedule_dispatch(kernel)

    def _release_fifo_credit(self, kernel: Any) -> None:
        if not self._credit_waiters:
            return
        blocker = self._credit_waiters.popleft()
        if not kernel.token(blocker).ready:
            kernel.produce_ephemeral_token(blocker)

    def snapshot(self) -> dict[str, Any]:
        return {
            "pe_count": self.pe_count,
            "cycle_ps": self.cycle_ps,
            "fifo_depth": self.fifo_depth,
            "queue_occupancy": len(self._queue),
            "active_request": None if self._active is None else self._active.request_id,
            "completed_requests": self.completed_requests,
            "processed_weight_elements": self.processed_weight_elements,
            "busy_ps": self.busy_ps,
            "queue_stalls": self.queue_stalls,
            "max_queue_occupancy": self.max_queue_occupancy,
        }
