"""Deterministic, idle-skipping event kernel."""

from __future__ import annotations

import heapq
from typing import Any

from .event import CompletionToken, Event, EventPriority
from .trace import TraceRecord, TraceWriter


class DeadlockError(RuntimeError):
    pass


class EventKernel:
    def __init__(self, trace_enabled: bool = True) -> None:
        self.now_ps = 0
        self._sequence = 0
        self._queue: list[Event] = []
        self._components: dict[str, Any] = {}
        self._tokens: dict[str, CompletionToken] = {}
        self._token_waiters: dict[
            str, list[tuple[str, str, Any, int, bool]]
        ] = {}
        self.peak_token_count = 0
        self.retired_token_count = 0
        self._active_required_tokens: set[str] = set()
        self.trace = TraceWriter() if trace_enabled else None

    def register(self, component: Any) -> None:
        self._components[component.name] = component

    def token(self, token_id: str) -> CompletionToken:
        # Avoid constructing a throw-away CompletionToken on every lookup.
        # Full-event traces query the same token many times across issue,
        # retry and completion paths.
        token = self._tokens.get(token_id)
        if token is None:
            token = CompletionToken(token_id)
            self._tokens[token_id] = token
            self.peak_token_count = max(self.peak_token_count, len(self._tokens))
        return token

    def produce_token(self, token_id: str, payload: Any = None) -> None:
        self.token(token_id).produce(self.now_ps, payload)
        waiters = self._token_waiters.pop(token_id, [])
        for target, kind, event_payload, priority, _consume in waiters:
            self.schedule(
                self.now_ps,
                target,
                kind,
                event_payload,
                priority=priority,
            )
        if waiters and all(waiter[4] for waiter in waiters):
            self.retire_token(token_id)

    def produce_ephemeral_token(self, token_id: str, payload: Any = None) -> None:
        """Produce a credit token that cannot gain subscribers after release."""

        self.produce_token(token_id, payload)
        if token_id in self._tokens and token_id not in self._active_required_tokens:
            self.retire_token(token_id)

    def retire_token(self, token_id: str) -> None:
        """Release a ready token after all architectural consumers have observed it."""

        token = self._tokens.get(token_id)
        if token is None:
            return
        if not token.ready:
            raise RuntimeError(f"cannot retire pending token {token_id}")
        if self._token_waiters.get(token_id):
            raise RuntimeError(f"cannot retire token {token_id} with pending waiters")
        del self._tokens[token_id]
        self.retired_token_count += 1

    def schedule_after_token(
        self,
        token_id: str,
        target: str,
        kind: str,
        payload: Any = None,
        priority: int = EventPriority.ISSUE,
        consume: bool = False,
    ) -> None:
        """Schedule an event when ``token_id`` is produced.

        Retry paths use this subscription instead of repeatedly polling a
        saturated resource. If the token is already ready, the event is
        scheduled immediately at the current simulation time.
        """

        if target not in self._components:
            raise KeyError(f"unknown event target: {target}")
        if self.token(token_id).ready:
            self.schedule(self.now_ps, target, kind, payload, priority=priority)
            if consume:
                self.retire_token(token_id)
            return
        self._token_waiters.setdefault(token_id, []).append(
            (target, kind, payload, int(priority), consume)
        )

    def prune_ready_tokens(self) -> int:
        """Drop tokens that have already been produced.

        The token map grows unboundedly across many blocks in a long run and
        is the dominant memory leak for full-workload schedules.  Tokens that
        are still pending (not ready) are kept; produced ones are safe to drop
        once a block's scheduling wave has been consumed.
        """
        ready = [tid for tid, tok in self._tokens.items() if tok.ready]
        for tid in ready:
            del self._tokens[tid]
        return len(ready)

    @property
    def component_names(self) -> tuple[str, ...]:
        """Registered component names, used to freeze a persistent HW boundary."""

        return tuple(sorted(self._components))

    def schedule(
        self,
        time_ps: int,
        target: str,
        kind: str,
        payload: Any = None,
        priority: int = EventPriority.ISSUE,
    ) -> Event:
        if time_ps < self.now_ps:
            raise ValueError("cannot schedule into the past")
        if target not in self._components:
            raise KeyError(f"unknown event target: {target}")
        event = Event(time_ps, int(priority), self._sequence, target, kind, payload)
        self._sequence += 1
        heapq.heappush(self._queue, event)
        return event

    def run(self, until_ps: int | None = None, require_tokens: tuple[str, ...] = ()) -> int:
        previous_required = self._active_required_tokens
        self._active_required_tokens = previous_required | set(require_tokens)
        while self._queue:
            event = heapq.heappop(self._queue)
            if until_ps is not None and event.time_ps > until_ps:
                heapq.heappush(self._queue, event)
                break
            self.now_ps = event.time_ps
            if self.trace is not None:
                self.trace.append(
                    TraceRecord(event.sequence, event.time_ps, event.target, event.kind, event.payload)
                )
            self._components[event.target].on_event(event, self)

        missing = [token for token in require_tokens if not self.token(token).ready]
        self._active_required_tokens = previous_required
        if missing and not self._queue:
            snapshots = {
                name: component.snapshot() for name, component in sorted(self._components.items())
            }
            raise DeadlockError(f"tokens not produced: {missing}; state={snapshots}")
        return self.now_ps

    def snapshot(self) -> dict[str, Any]:
        return {
            "now_ps": self.now_ps,
            "pending_events": len(self._queue),
            "token_waiters": sum(len(items) for items in self._token_waiters.values()),
            "peak_tokens": self.peak_token_count,
            "retired_tokens": self.retired_token_count,
            "tokens": {
                key: {"ready": value.ready, "produced_at_ps": value.produced_at_ps}
                for key, value in sorted(self._tokens.items())
            },
            "components": {
                name: component.snapshot() for name, component in sorted(self._components.items())
            },
        }
