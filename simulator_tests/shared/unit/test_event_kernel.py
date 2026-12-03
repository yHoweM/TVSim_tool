from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from tvsim_core.engine.event import EventPriority
from tvsim_core.engine.kernel import DeadlockError, EventKernel


@dataclass
class Recorder:
    name: str = "recorder"
    seen: list[str] = field(default_factory=list)

    def on_event(self, event, kernel) -> None:
        self.seen.append(event.kind)
        if event.kind == "finish":
            kernel.produce_token("done")

    def snapshot(self):
        return {"seen": list(self.seen)}


def run_trace():
    kernel = EventKernel()
    recorder = Recorder()
    kernel.register(recorder)
    kernel.schedule(10, recorder.name, "issue", priority=EventPriority.ISSUE)
    kernel.schedule(10, recorder.name, "complete", priority=EventPriority.COMPLETION)
    kernel.schedule(20, recorder.name, "finish", priority=EventPriority.COMPLETION)
    kernel.run(require_tokens=("done",))
    return recorder.seen, kernel.trace.jsonl(), kernel.trace.digest()


def test_event_order_and_replay_are_deterministic() -> None:
    first = run_trace()
    second = run_trace()
    assert first == second
    assert first[0] == ["complete", "issue", "finish"]


def test_deadlock_reports_unproduced_tokens() -> None:
    kernel = EventKernel()
    kernel.register(Recorder())
    with pytest.raises(DeadlockError, match="missing"):
        kernel.run(require_tokens=("missing",))


def test_cannot_schedule_into_past() -> None:
    kernel = EventKernel()
    kernel.register(Recorder())
    kernel.schedule(5, "recorder", "first")
    kernel.run()
    with pytest.raises(ValueError, match="past"):
        kernel.schedule(4, "recorder", "invalid")
