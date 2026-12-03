"""Credit-based request NoC with explicit downstream backpressure."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from tvsim_core.memory.interface import MemoryCompletion, MemoryRequest, accepted_token, complete_request
from tvsim_core.engine.event import Accepted, Event, EventPriority, Retry


@dataclass(frozen=True)
class _InFlight:
    original: MemoryRequest
    wakeup_token: str
    downstream_request: MemoryRequest


class CreditNoC:
    def __init__(
        self,
        name: str,
        downstream: Any,
        credits: int,
        latency_ps: int = 0,
        link_bytes_per_cycle: int = 0,
        cycle_ps: int = 1,
    ) -> None:
        if credits <= 0:
            raise ValueError("credits must be positive")
        if latency_ps < 0 or link_bytes_per_cycle < 0 or cycle_ps <= 0:
            raise ValueError("NoC latency/link width must be non-negative and cycle positive")
        self.name = name
        self.downstream = downstream
        self.credits = credits
        self.latency_ps = latency_ps
        self.link_bytes_per_cycle = link_bytes_per_cycle
        self.cycle_ps = cycle_ps
        self._inflight: dict[str, _InFlight] = {}
        self._sequence = 0
        self._forward_link_free_ps = 0
        self.link_busy_ps = 0
        self.transferred_bytes = 0

    @property
    def available_credits(self) -> int:
        return self.credits - len(self._inflight)

    def try_accept(self, request: MemoryRequest, now_ps: int, kernel: Any):
        if self.available_credits == 0:
            wakeup = next(iter(self._inflight.values())).wakeup_token
            return Retry("no-credit", wakeup, self.name)

        sequence = self._sequence
        self._sequence += 1
        downstream_token = f"{self.name}:downstream:{sequence}"
        wakeup = f"{self.name}:credit:{sequence}"
        wrapped = replace(
            request,
            request_id=f"{request.request_id}@{self.name}:{sequence}",
            completion_token=downstream_token,
            completion_target=self.name,
            completion_kind="noc_downstream_complete",
            completion_payload=None,
            produce_completion_token=False,
        )
        if self.link_bytes_per_cycle:
            transfer_cycles = (
                request.size_bytes + self.link_bytes_per_cycle - 1
            ) // self.link_bytes_per_cycle
            service_ps = transfer_cycles * self.cycle_ps
        else:
            service_ps = 0
        forward_start = max(now_ps, self._forward_link_free_ps)
        forward_complete = forward_start + service_ps
        self._forward_link_free_ps = forward_complete
        self.link_busy_ps += service_ps
        self.transferred_bytes += request.size_bytes
        self._inflight[downstream_token] = _InFlight(request, wakeup, wrapped)
        kernel.schedule(
            forward_complete,
            self.name,
            "noc_forward",
            downstream_token,
            priority=EventPriority.ISSUE,
        )
        return accepted_token(request, self.name)

    def on_event(self, event: Event, kernel: Any) -> None:
        if event.kind == "noc_forward":
            token = str(event.payload)
            inflight = self._inflight[token]
            result = self.downstream.try_accept(
                inflight.downstream_request, kernel.now_ps, kernel
            )
            if isinstance(result, Retry):
                kernel.schedule_after_token(
                    result.wakeup_token,
                    self.name,
                    "noc_forward",
                    token,
                    priority=EventPriority.ISSUE,
                )
                return
            if not isinstance(result, Accepted):
                raise TypeError("downstream returned an invalid acceptance result")
            return
        if event.kind == "noc_downstream_complete":
            completion = event.payload
            if not isinstance(completion, MemoryCompletion):
                raise TypeError("NoC completion payload must be MemoryCompletion")
            token = completion.request.token(self.downstream.name)
            kernel.schedule(
                kernel.now_ps + self.latency_ps,
                self.name,
                "noc_return",
                (token, completion.payload),
                priority=EventPriority.COMPLETION,
            )
            return
        if event.kind == "noc_return":
            token, payload = event.payload
            inflight = self._inflight.pop(token)
            complete_request(kernel, self.name, inflight.original, payload)
            kernel.produce_ephemeral_token(inflight.wakeup_token)
            return
        raise ValueError(f"{self.name}: unknown event {event.kind}")

    def snapshot(self) -> dict[str, Any]:
        return {
            "credits": self.credits,
            "available_credits": self.available_credits,
            "latency_ps": self.latency_ps,
            "link_bytes_per_cycle": self.link_bytes_per_cycle,
            "cycle_ps": self.cycle_ps,
            "forward_link_free_ps": self._forward_link_free_ps,
            "link_busy_ps": self.link_busy_ps,
            "transferred_bytes": self.transferred_bytes,
            "inflight": len(self._inflight),
        }
