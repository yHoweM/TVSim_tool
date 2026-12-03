"""Core event types for the TVSim event kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, order=True, slots=True)
class Event:
    """A single scheduled event."""

    time_ps: int
    priority: int
    sequence: int
    target: str
    kind: str
    payload: Any = field(compare=False)


@dataclass(slots=True)
class CompletionToken:
    """A token produced when an operation completes."""

    token_id: str
    produced_at_ps: int | None = None
    payload: Any = None
    ready: bool = False

    def produce(self, time_ps: int, payload: Any = None) -> None:
        if self.ready:
            raise RuntimeError(f"token {self.token_id} produced more than once")
        self.ready = True
        self.produced_at_ps = time_ps
        self.payload = payload


class Accepted:
    """Resource accepted a request and will produce *completion_token*."""

    def __init__(self, completion_token: str) -> None:
        self.completion_token = completion_token


class Retry:
    """Resource could not accept the request; retry when *wakeup_token* is ready."""

    def __init__(self, reason: str, blocker: str, target: str) -> None:
        self.reason = reason
        self.blocker = blocker
        self.wakeup_token = blocker
        self.target = target


AcceptResult = Accepted | Retry


class EventPriority:
    COMPLETION = 0
    COMMIT = 1
    DISPATCH = 2
    ISSUE = 3
    TRACE = 4
