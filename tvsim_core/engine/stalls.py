"""Deterministic accounting for component backpressure."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from tvsim_core.engine.event import Retry


@dataclass(frozen=True)
class StallRecord:
    component: str
    reason: str
    time_ps: int
    wakeup_token: str
    blocker: str | None


class StallTracker:
    def __init__(self) -> None:
        self.records: list[StallRecord] = []

    def record(self, component: str, retry: Retry, time_ps: int) -> None:
        self.records.append(
            StallRecord(
                component,
                retry.reason,
                time_ps,
                retry.wakeup_token,
                retry.blocker,
            )
        )

    def count(self, reason: str | None = None, component: str | None = None) -> int:
        return sum(
            1
            for item in self.records
            if (reason is None or item.reason == reason)
            and (component is None or item.component == component)
        )

    def snapshot(self) -> dict[str, Any]:
        by_reason = Counter(item.reason for item in self.records)
        by_component = Counter(item.component for item in self.records)
        return {
            "total": len(self.records),
            "by_reason": dict(sorted(by_reason.items())),
            "by_component": dict(sorted(by_component.items())),
        }
