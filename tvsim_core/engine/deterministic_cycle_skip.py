"""Exact cycle skipping at proven quiescent full-event boundaries.

The skipper never estimates a transition.  It observes two explicitly executed
transitions, requires their future-relevant hardware states to match, and then
applies the measured counter and time delta for additional repetitions.  Only
empty event/resource queues are supported; a non-quiescent or unknown resource
causes the optimization to be rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Iterable


class CycleSkipRejected(RuntimeError):
    """The requested boundary cannot be proven safe for deterministic skipping."""


@dataclass(frozen=True)
class CycleBoundary:
    now_ps: int
    state: dict[str, Any]
    state_sha256: str
    counters: dict[str, dict[str, int]]
    kernel_sequence: int
    retired_token_count: int


def _relative_future(time_ps: int, now_ps: int) -> int:
    return max(0, int(time_ps) - int(now_ps))


def _require_empty(component: Any, condition: bool, detail: str) -> None:
    if not condition:
        raise CycleSkipRejected(f"{component.name}: non-quiescent {detail}")


def _component_state(component: Any, now_ps: int) -> dict[str, Any]:
    """Return only state that can change the next accepted request's behavior."""

    module = type(component).__module__
    kind = type(component).__name__

    if module == "tvsim_core.arch.pe_array" and kind == "PEArray":
        _require_empty(
            component,
            not component._queue
            and component._active is None
            and not component._completion_queue
            and not component._credit_waiters
            and component._dispatch_scheduled_at is None,
            "PE queues",
        )
        if component.retain_history:
            raise CycleSkipRejected(f"{component.name}: retained PE history is enabled")
        return {"type": kind, "idle": True}

    if module == "tvsim_core.arch.vector_pipeline" and kind == "VectorPipeline":
        _require_empty(
            component,
            not component._queue
            and not component._active
            and not component._register_writers
            and not component._pending_count
            and not component._blocked_by
            and not component._credit_waiters
            and component._dispatch_scheduled_at is None,
            "vector queues/scoreboard",
        )
        if component.retain_history:
            raise CycleSkipRejected(f"{component.name}: retained vector history is enabled")
        return {
            "type": kind,
            "unit_cooldown_ps": {
                opcode: _relative_future(time_ps, now_ps)
                for opcode, time_ps in sorted(component._unit_next_issue_ps.items())
            },
        }

    if module == "tvsim_core.arch.dma" and kind == "DMAEngine":
        _require_empty(component, not component._active, "DMA transfers")
        return {"type": "ResourceDMA", "idle": True}

    if module == "tvsim_core.arch.noc" and kind == "CreditNoC":
        _require_empty(component, not component._inflight, "NoC transfers")
        return {
            "type": kind,
            "forward_cooldown_ps": _relative_future(
                component._forward_link_free_ps, now_ps
            ),
        }

    if module == "tvsim_core.arch.sram" and kind == "BankedSRAM":
        _require_empty(
            component,
            all(not bank for bank in component._banks)
            and not component._group_pending,
            "SRAM banks",
        )
        return {"type": kind, "idle": True}

    if module == "tvsim_core.arch.register_file" and kind == "RegisterFile":
        _require_empty(component, not component._pending, "RF requests")
        return {
            "type": kind,
            "read_cooldown_ps": _relative_future(
                component._read_busy_until_ps, now_ps
            ),
            "write_cooldown_ps": _relative_future(
                component._write_busy_until_ps, now_ps
            ),
        }

    if module == "tvsim_core.memory.fixed_latency" and kind == "FixedLatencyMemory":
        _require_empty(component, not component._pending, "memory requests")
        return {"type": kind, "idle": True}

    if module == "tvsim_core.memory.global_sram" and kind == "GlobalSRAM":
        _require_empty(component, not component._pending, "global-SRAM requests")
        return {"type": kind, "idle": True}

    if module == "tvsim_core.memory.dma" and kind == "DMAEngine":
        _require_empty(
            component,
            not component._queue
            and not component._pending
            and not component._tick_scheduled,
            "memory-DMA requests",
        )
        return {"type": "MemoryDMA", "idle": True}

    # HBWMEMAnalyticalBackend inherits this implementation from
    # BandwidthQueuedMemory, so use attributes rather than an exact module.
    if kind in {"BandwidthQueuedMemory", "HBWMEMAnalyticalBackend"}:
        _require_empty(
            component,
            not component._queue and not component._tick_scheduled,
            "bandwidth-memory requests",
        )
        if component.capacity_bytes is None:
            capacity_regime = "unbounded"
        else:
            residual = component.capacity_bytes - component.resident_bytes
            capacity_regime = (
                "saturated" if component._streamed_bytes >= residual else "below"
            )
        if component.row_size_bytes > 0:
            service_state: dict[str, Any] = {
                "last_row_by_bank": list(component._bank_last_row),
                "bank_cooldown_ps": [
                    _relative_future(time_ps, now_ps)
                    for time_ps in component._bank_next_free
                ],
            }
        else:
            service_state = {
                "channel_cooldown_ps": _relative_future(
                    component._next_free_ps, now_ps
                )
            }
        return {
            "type": kind,
            "capacity_regime": capacity_regime,
            **service_state,
        }

    if module == "tvsim_core.dispatch.dispatcher" and kind == "_TraceMarker":
        return {"type": kind}

    raise CycleSkipRejected(
        f"{getattr(component, 'name', kind)}: unsupported persistent component "
        f"{module}.{kind}"
    )


_COUNTER_FIELDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("tvsim_core.arch.pe_array", "PEArray"): (
        "_credit_sequence",
        "completed_tile_count",
        "issue_stalls",
        "completion_stalls",
        "busy_cycles",
        "local_sram_read_bytes",
        "local_sram_write_bytes",
        "rf_read_bytes",
        "rf_write_bytes",
    ),
    ("tvsim_core.arch.vector_pipeline", "VectorPipeline"): (
        "_next_entry_id",
        "_credit_sequence",
        "completed_instruction_count",
        "_busy_ps",
        "queue_stalls",
        "scoreboard_stalls",
        "ii_stalls",
        "local_sram_read_bytes",
        "local_sram_write_bytes",
        "rf_read_bytes",
        "rf_write_bytes",
    ),
    ("tvsim_core.arch.dma", "DMAEngine"): ("_sequence",),
    ("tvsim_core.arch.noc", "CreditNoC"): (
        "_sequence",
        "link_busy_ps",
        "transferred_bytes",
    ),
    ("tvsim_core.arch.sram", "BankedSRAM"): (
        "_next_wakeup",
        "capacity_retry_count",
        "read_bytes",
        "write_bytes",
    ),
    ("tvsim_core.arch.register_file", "RegisterFile"): (
        "_next_wakeup",
        "_busy_ps",
        "read_bytes",
        "write_bytes",
    ),
    ("tvsim_core.memory.fixed_latency", "FixedLatencyMemory"): (
        "_next_wakeup",
        "_busy_ps",
        "read_bytes",
        "write_bytes",
    ),
    ("tvsim_core.memory.global_sram", "GlobalSRAM"): (
        "_next_wakeup",
        "_busy_ps",
        "_capacity_retry_count",
    ),
    ("tvsim_core.memory.bandwidth_modeled", "BandwidthQueuedMemory"): (
        "_next_wakeup",
        "_busy_ps",
        "_streamed_bytes",
        "row_hits",
        "row_misses",
        "row_cold",
    ),
    ("tvsim_core.memory.hb_wmem_analytical", "HBWMEMAnalyticalBackend"): (
        "_next_wakeup",
        "_busy_ps",
        "_streamed_bytes",
        "row_hits",
        "row_misses",
        "row_cold",
    ),
    ("tvsim_core.memory.dma", "DMAEngine"): (),
    ("tvsim_core.dispatch.dispatcher", "_TraceMarker"): (),
}


def _component_counters(component: Any) -> dict[str, int]:
    key = (type(component).__module__, type(component).__name__)
    try:
        fields = _COUNTER_FIELDS[key]
    except KeyError as error:
        raise CycleSkipRejected(
            f"{component.name}: no counter contract for {key[0]}.{key[1]}"
        ) from error
    counters: dict[str, int] = {}
    for field in fields:
        value = getattr(component, field)
        if not isinstance(value, int):
            raise CycleSkipRejected(
                f"{component.name}.{field}: cycle counter must be an integer"
            )
        counters[field] = value
    return counters


def capture_cycle_boundary(
    kernel: Any,
    component_names: Iterable[str],
) -> CycleBoundary:
    """Capture a digestible boundary after every event and waiter is drained."""

    if kernel._queue:
        raise CycleSkipRejected("event kernel still has pending events")
    if kernel._token_waiters:
        raise CycleSkipRejected("event kernel still has token waiters")
    pending_tokens = sorted(
        token_id for token_id, token in kernel._tokens.items() if not token.ready
    )
    if pending_tokens:
        raise CycleSkipRejected(
            f"event kernel still has pending tokens: {pending_tokens[:4]}"
        )

    names = tuple(sorted(set(component_names)))
    state = {
        name: _component_state(kernel._components[name], kernel.now_ps)
        for name in names
    }
    encoded = json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    counters = {
        name: _component_counters(kernel._components[name]) for name in names
    }
    return CycleBoundary(
        now_ps=kernel.now_ps,
        state=state,
        state_sha256=sha256(encoded).hexdigest(),
        counters=counters,
        kernel_sequence=kernel._sequence,
        retired_token_count=kernel.retired_token_count,
    )


def _capacity_safe_repetitions(
    component: Any,
    before: CycleBoundary,
    after: CycleBoundary,
    requested: int,
) -> int:
    if not hasattr(component, "_streamed_bytes") or component.capacity_bytes is None:
        return requested
    residual = component.capacity_bytes - component.resident_bytes
    current = after.counters[component.name]["_streamed_bytes"]
    previous = before.counters[component.name]["_streamed_bytes"]
    delta = current - previous
    if current >= residual or delta <= 0:
        return requested
    return min(requested, max(0, (residual - current) // delta))


def safe_repetition_count(
    kernel: Any,
    before: CycleBoundary,
    after: CycleBoundary,
    requested: int,
) -> int:
    """Return repetitions that cannot cross a capacity-pressure transition."""

    if requested < 0:
        raise ValueError("requested repetitions must be non-negative")
    if before.state_sha256 != after.state_sha256:
        return 0
    safe = requested
    for name in before.counters:
        safe = _capacity_safe_repetitions(
            kernel._components[name], before, after, safe
        )
    return safe


def fast_forward_cycles(
    kernel: Any,
    before: CycleBoundary,
    after: CycleBoundary,
    repetitions: int,
) -> int:
    """Apply measured quiescent transition deltas and return skipped cycles."""

    safe = safe_repetition_count(kernel, before, after, repetitions)
    if safe <= 0:
        return 0
    for name, after_counters in after.counters.items():
        component = kernel._components[name]
        before_counters = before.counters[name]
        for field, end_value in after_counters.items():
            delta = end_value - before_counters[field]
            if delta < 0:
                raise CycleSkipRejected(
                    f"{name}.{field}: cycle counter decreased by {delta}"
                )
            setattr(component, field, end_value + delta * safe)

    time_delta = after.now_ps - before.now_ps
    sequence_delta = after.kernel_sequence - before.kernel_sequence
    retired_delta = after.retired_token_count - before.retired_token_count
    if min(time_delta, sequence_delta, retired_delta) < 0:
        raise CycleSkipRejected("kernel cycle counters must be monotonic")
    kernel.now_ps = after.now_ps + time_delta * safe
    kernel._sequence = after.kernel_sequence + sequence_delta * safe
    kernel.retired_token_count = (
        after.retired_token_count + retired_delta * safe
    )
    return safe
