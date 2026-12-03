"""Full-event EdgeDRNN target model.

The model follows the public EdgeDRNN data path: one delta-state element is
scanned per cycle, every active column emits its complete INT8 weight column
as physical 64-bit transactions, and each completed transaction feeds the
finite FIFO of an eight-PE vector MAC array. No column-level or operator-level
memory request aggregation is used.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from tvsim_core.arch.streaming_mac import StreamingMac, StreamingMacRequest
from tvsim_core.engine.event import Accepted, Event, EventPriority, Retry
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.memory.bandwidth_modeled import BandwidthQueuedMemory
from tvsim_core.memory.interface import MemoryRequest, MemorySpace, TrafficClass


@dataclass(frozen=True)
class EdgeDRNNHardware:
    clock_hz: int = 125_000_000
    pe_count: int = 8
    weight_port_bits: int = 64
    weight_precision_bits: int = 8
    activation_precision_bits: int = 16
    weight_bandwidth_bytes_per_second: int = 1_000_000_000
    delta_fifo_depth: int = 32
    weight_fifo_depth: int = 32

    def __post_init__(self) -> None:
        values = (
            self.clock_hz,
            self.pe_count,
            self.weight_port_bits,
            self.weight_precision_bits,
            self.activation_precision_bits,
            self.weight_bandwidth_bytes_per_second,
            self.delta_fifo_depth,
            self.weight_fifo_depth,
        )
        if any(value <= 0 for value in values):
            raise ValueError("all EdgeDRNN hardware parameters must be positive")
        if 1_000_000_000_000 % self.clock_hz:
            raise ValueError("clock_hz must have an integer period in picoseconds")
        if self.weight_port_bits % 8 or self.weight_precision_bits % 8:
            raise ValueError("the event model requires byte-addressable port and weights")

    @property
    def cycle_ps(self) -> int:
        return 1_000_000_000_000 // self.clock_hz

    @property
    def weight_beat_bytes(self) -> int:
        return self.weight_port_bits // 8

    @property
    def weight_bytes_per_element(self) -> int:
        return self.weight_precision_bits // 8

    @property
    def weight_bandwidth_bytes_per_ps(self) -> float:
        return self.weight_bandwidth_bytes_per_second / 1_000_000_000_000


@dataclass(frozen=True)
class EdgeDRNNWorkload:
    layers: int
    input_size: int
    hidden_size: int
    active_x_columns: int
    active_h_columns: int
    timesteps: int = 1
    active_total_columns_by_timestep: tuple[int, ...] = ()
    active_columns_by_layer_by_timestep: tuple[tuple[int, ...], ...] = ()
    schedule_contract: str = "published_equation8"

    def __post_init__(self) -> None:
        if self.layers <= 0 or self.input_size <= 0 or self.hidden_size <= 0:
            raise ValueError("layers, input_size and hidden_size must be positive")
        if self.timesteps <= 0:
            raise ValueError("timesteps must be positive")
        if self.schedule_contract not in {"published_equation8", "rtl_fsm"}:
            raise ValueError("unknown EdgeDRNN schedule_contract")
        if not 0 <= self.active_x_columns <= self.x_columns_per_timestep:
            raise ValueError("active_x_columns is outside the available x columns")
        if not 0 <= self.active_h_columns <= self.h_columns_per_timestep:
            raise ValueError("active_h_columns is outside the available h columns")
        if self.active_total_columns_by_timestep:
            if len(self.active_total_columns_by_timestep) != self.timesteps:
                raise ValueError("active_total_columns_by_timestep must match timesteps")
            total = self.x_columns_per_timestep + self.h_columns_per_timestep
            if any(not 0 <= count <= total for count in self.active_total_columns_by_timestep):
                raise ValueError("per-timestep active column count is outside the scan range")
        if self.active_columns_by_layer_by_timestep:
            if self.active_total_columns_by_timestep:
                raise ValueError("aggregate and per-layer active traces are mutually exclusive")
            if len(self.active_columns_by_layer_by_timestep) != self.timesteps:
                raise ValueError("active_columns_by_layer_by_timestep must match timesteps")
            layer_totals = (self.input_size + self.hidden_size,) + (
                (2 * self.hidden_size,) * (self.layers - 1)
            )
            for counts in self.active_columns_by_layer_by_timestep:
                if len(counts) != self.layers:
                    raise ValueError("each active-column trace entry must cover all layers")
                if any(
                    not 0 <= count <= total
                    for count, total in zip(counts, layer_totals)
                ):
                    raise ValueError("per-layer active column count is outside the scan range")

    @property
    def x_columns_per_timestep(self) -> int:
        return self.input_size + self.hidden_size * (self.layers - 1)

    @property
    def h_columns_per_timestep(self) -> int:
        return self.hidden_size * self.layers

    @classmethod
    def from_sparsity_percent(
        cls,
        *,
        layers: int,
        input_size: int,
        hidden_size: int,
        gamma_x_percent: str | float,
        gamma_h_percent: str | float,
        timesteps: int = 1,
    ) -> "EdgeDRNNWorkload":
        gamma_x = Fraction(str(gamma_x_percent)) / 100
        gamma_h = Fraction(str(gamma_h_percent)) / 100
        if not 0 <= gamma_x <= 1 or not 0 <= gamma_h <= 1:
            raise ValueError("sparsity percentages must be in [0, 100]")
        x_total = input_size + hidden_size * (layers - 1)
        h_total = hidden_size * layers
        return cls(
            layers=layers,
            input_size=input_size,
            hidden_size=hidden_size,
            active_x_columns=_round_fraction(x_total * (1 - gamma_x)),
            active_h_columns=_round_fraction(h_total * (1 - gamma_h)),
            timesteps=timesteps,
        )


def _round_fraction(value: Fraction) -> int:
    """Round a non-negative fraction to nearest integer, ties upward."""

    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


@dataclass
class _PendingColumn:
    source_id: str
    address: int
    remaining_bytes: int
    beat_index: int = 0


class _EdgeDRNNController:
    def __init__(
        self,
        *,
        name: str,
        hardware: EdgeDRNNHardware,
        workload: EdgeDRNNWorkload,
        weight_memory: BandwidthQueuedMemory,
        mac: StreamingMac,
    ) -> None:
        self.name = name
        self.hardware = hardware
        self.workload = workload
        self.weight_memory = weight_memory
        self.mac = mac
        self.done_token = f"{name}.done"
        self._sources = self._build_sources()
        self._source_index = 0
        self._element_index = 0
        self._category_position = {"x": 0, "h": 0}
        self._total_position = 0
        self._layer_position = 0
        self._columns: deque[_PendingColumn] = deque()
        self._memory_outstanding = False
        self._held_mac_request: StreamingMacRequest | None = None
        self._scan_done = False
        self._activation_remaining = 0
        self._scanner_blocked_since_ps: int | None = None
        self._scan_event_scheduled = False
        self._timestep = 0
        self._current_layer = 0
        self._timestep_start_ps = 0
        self.timestep_makespans_ps: list[int] = []
        self.scanned_elements = 0
        self.scanner_stall_ps = 0
        self.active_x_columns = 0
        self.active_h_columns = 0
        self.weight_bytes = 0
        self.weight_beats = 0
        self.completed_mac_beats = 0
        self.activation_cycles = 0
        self.feedback_control_cycles = 0
        self.input_restart_cycles = 0
        self.max_delta_fifo_occupancy = 0

    def _build_sources(self) -> tuple[tuple[str, str, int, int], ...]:
        sources: list[tuple[str, str, int, int]] = []
        address = 0
        column_bytes = 3 * self.workload.hidden_size * self.hardware.weight_bytes_per_element
        for layer in range(self.workload.layers):
            x_size = self.workload.input_size if layer == 0 else self.workload.hidden_size
            sources.append((f"layer{layer}.x", "x", x_size, address))
            address += x_size * column_bytes
            sources.append((f"layer{layer}.h", "h", self.workload.hidden_size, address))
            address += self.workload.hidden_size * column_bytes
        return tuple(sources)

    def start(self, kernel: EventKernel) -> None:
        kernel.schedule(0, self.name, "begin_timestep", priority=EventPriority.ISSUE)

    def on_event(self, event: Event, kernel: EventKernel) -> None:
        if event.kind == "begin_timestep":
            self._begin_timestep(kernel)
        elif event.kind == "scan_element":
            self._scan_event_scheduled = False
            self._scan_element(kernel)
        elif event.kind == "weight_beat_ready":
            self._memory_outstanding = False
            self._accept_weight_beat(event.payload.request, kernel)
        elif event.kind == "retry_mac":
            self._retry_mac(kernel)
        elif event.kind == "streaming_mac_complete":
            self.completed_mac_beats += 1
            self._check_matrix_complete(kernel)
        elif event.kind == "activation_cycle":
            self._activation_cycle(kernel)
        elif event.kind == "begin_next_layer":
            self._begin_next_layer(kernel)
        else:
            raise ValueError(f"{self.name}: unknown event {event.kind}")

    def _begin_timestep(self, kernel: EventKernel) -> None:
        self._source_index = 0
        self._element_index = 0
        self._category_position = {"x": 0, "h": 0}
        self._total_position = 0
        self._layer_position = 0
        self._current_layer = 0
        self._scan_done = False
        self._timestep_start_ps = kernel.now_ps
        self._schedule_scan(kernel)

    def _schedule_scan(self, kernel: EventKernel) -> None:
        if self._scan_event_scheduled or self._scan_done:
            return
        self._scan_event_scheduled = True
        kernel.schedule(
            kernel.now_ps + self.hardware.cycle_ps,
            self.name,
            "scan_element",
            priority=EventPriority.ISSUE,
        )

    def _scan_element(self, kernel: EventKernel) -> None:
        source_id, category, size, base_address = self._sources[self._source_index]
        if self.workload.active_columns_by_layer_by_timestep:
            position = self._layer_position
            total = (
                self.workload.input_size + self.workload.hidden_size
                if self._current_layer == 0
                else 2 * self.workload.hidden_size
            )
            active_count = self.workload.active_columns_by_layer_by_timestep[
                self._timestep
            ][self._current_layer]
        elif self.workload.active_total_columns_by_timestep:
            position = self._total_position
            total = (
                self.workload.x_columns_per_timestep
                + self.workload.h_columns_per_timestep
            )
            active_count = self.workload.active_total_columns_by_timestep[self._timestep]
        else:
            position = self._category_position[category]
            total = (
                self.workload.x_columns_per_timestep
                if category == "x"
                else self.workload.h_columns_per_timestep
            )
            active_count = (
                self.workload.active_x_columns
                if category == "x"
                else self.workload.active_h_columns
            )
        is_active = ((position + 1) * active_count) // total > (position * active_count) // total
        if is_active and len(self._columns) >= self.hardware.delta_fifo_depth:
            self._scanner_blocked_since_ps = kernel.now_ps
            return

        self._category_position[category] += 1
        self._total_position += 1
        self._layer_position += 1
        self.scanned_elements += 1
        if is_active:
            column_bytes = 3 * self.workload.hidden_size * self.hardware.weight_bytes_per_element
            self._columns.append(
                _PendingColumn(
                    source_id=source_id,
                    address=base_address + self._element_index * column_bytes,
                    remaining_bytes=column_bytes,
                )
            )
            if category == "x":
                self.active_x_columns += 1
            else:
                self.active_h_columns += 1
            self.max_delta_fifo_occupancy = max(
                self.max_delta_fifo_occupancy, len(self._columns)
            )
            self._pump_weight_memory(kernel)

        self._element_index += 1
        if self._element_index == size:
            self._source_index += 1
            self._element_index = 0
        layer_serial_end = (
            bool(self.workload.active_columns_by_layer_by_timestep)
            and self._source_index == 2 * (self._current_layer + 1)
        )
        if self._source_index == len(self._sources) or layer_serial_end:
            self._scan_done = True
            self._check_matrix_complete(kernel)
        else:
            self._schedule_scan(kernel)

    def _pump_weight_memory(self, kernel: EventKernel) -> None:
        if self._memory_outstanding or self._held_mac_request is not None or not self._columns:
            return
        column = self._columns[0]
        size_bytes = min(self.hardware.weight_beat_bytes, column.remaining_bytes)
        request_id = (
            f"t{self._timestep}.{column.source_id}.a{column.address}.b{column.beat_index}"
        )
        request = MemoryRequest(
            request_id=request_id,
            address=column.address + column.beat_index * self.hardware.weight_beat_bytes,
            size_bytes=size_bytes,
            completion_target=self.name,
            completion_kind="weight_beat_ready",
            produce_completion_token=False,
            memory_space=MemorySpace.LPDDR5,
        )
        result = self.weight_memory.try_accept(request, kernel.now_ps, kernel)
        if not isinstance(result, Accepted):
            raise RuntimeError("the serial EdgeDRNN weight port unexpectedly rejected a beat")
        self._memory_outstanding = True
        self.weight_bytes += size_bytes
        self.weight_beats += 1
        column.remaining_bytes -= size_bytes
        column.beat_index += 1
        if column.remaining_bytes == 0:
            self._columns.popleft()
            self._resume_scanner(kernel)

    def _accept_weight_beat(self, request: MemoryRequest, kernel: EventKernel) -> None:
        mac_request = StreamingMacRequest(
            request_id=request.request_id,
            weight_elements=(
                request.size_bytes * 8 // self.hardware.weight_precision_bits
            ),
            completion_target=self.name,
            completion_kind="streaming_mac_complete",
            produce_completion_token=False,
        )
        result = self.mac.try_accept(mac_request, kernel.now_ps, kernel)
        if isinstance(result, Retry):
            self._held_mac_request = mac_request
            kernel.schedule_after_token(
                result.wakeup_token,
                self.name,
                "retry_mac",
                priority=EventPriority.ISSUE,
                consume=True,
            )
            return
        self._pump_weight_memory(kernel)
        self._check_matrix_complete(kernel)

    def _retry_mac(self, kernel: EventKernel) -> None:
        request = self._held_mac_request
        if request is None:
            raise RuntimeError("MAC retry fired without a held weight beat")
        result = self.mac.try_accept(request, kernel.now_ps, kernel)
        if isinstance(result, Retry):
            kernel.schedule_after_token(
                result.wakeup_token,
                self.name,
                "retry_mac",
                priority=EventPriority.ISSUE,
                consume=True,
            )
            return
        self._held_mac_request = None
        self._pump_weight_memory(kernel)
        self._check_matrix_complete(kernel)

    def _resume_scanner(self, kernel: EventKernel) -> None:
        if self._scanner_blocked_since_ps is None:
            return
        self.scanner_stall_ps += kernel.now_ps - self._scanner_blocked_since_ps
        self._scanner_blocked_since_ps = None
        self._schedule_scan(kernel)

    def _check_matrix_complete(self, kernel: EventKernel) -> None:
        if not self._scan_done:
            return
        if self._columns or self._memory_outstanding or self._held_mac_request is not None:
            return
        if not self.mac.is_idle or self._activation_remaining:
            return
        if self.workload.schedule_contract == "rtl_fsm":
            groups = self.workload.hidden_size // self.hardware.pe_count
            self._activation_remaining = 5 * (groups + 1) + 1
        else:
            self._activation_remaining = math.ceil(
                3 * self.workload.hidden_size / self.hardware.pe_count
            )
        kernel.schedule(
            kernel.now_ps + self.hardware.cycle_ps,
            self.name,
            "activation_cycle",
            priority=EventPriority.ISSUE,
        )

    def _activation_cycle(self, kernel: EventKernel) -> None:
        self._activation_remaining -= 1
        self.activation_cycles += 1
        if self._activation_remaining:
            kernel.schedule(
                kernel.now_ps + self.hardware.cycle_ps,
                self.name,
                "activation_cycle",
                priority=EventPriority.ISSUE,
            )
            return
        if (
            self.workload.active_columns_by_layer_by_timestep
            and self._current_layer + 1 < self.workload.layers
        ):
            self._current_layer += 1
            self._layer_position = 0
            self._scan_done = False
            if self.workload.schedule_contract == "rtl_fsm":
                feedback_cycles = self.workload.hidden_size // self.hardware.pe_count + 6
                self.feedback_control_cycles += feedback_cycles
                kernel.schedule(
                    kernel.now_ps + feedback_cycles * self.hardware.cycle_ps,
                    self.name,
                    "begin_next_layer",
                    priority=EventPriority.ISSUE,
                )
            else:
                self._schedule_scan(kernel)
            return
        self.timestep_makespans_ps.append(kernel.now_ps - self._timestep_start_ps)
        self._timestep += 1
        if self._timestep == self.workload.timesteps:
            kernel.produce_token(self.done_token)
        else:
            restart_cycles = 9 if self.workload.schedule_contract == "rtl_fsm" else 0
            self.input_restart_cycles += restart_cycles
            kernel.schedule(
                kernel.now_ps + restart_cycles * self.hardware.cycle_ps,
                self.name,
                "begin_timestep",
                priority=EventPriority.ISSUE,
            )

    def _begin_next_layer(self, kernel: EventKernel) -> None:
        self._schedule_scan(kernel)

    def snapshot(self) -> dict[str, Any]:
        return {
            "timestep": self._timestep,
            "scan_done": self._scan_done,
            "delta_fifo_occupancy": len(self._columns),
            "memory_outstanding": self._memory_outstanding,
            "held_mac_request": self._held_mac_request is not None,
            "scanned_elements": self.scanned_elements,
            "scanner_stall_ps": self.scanner_stall_ps,
            "active_x_columns": self.active_x_columns,
            "active_h_columns": self.active_h_columns,
            "weight_bytes": self.weight_bytes,
            "weight_beats": self.weight_beats,
            "completed_mac_beats": self.completed_mac_beats,
            "activation_cycles": self.activation_cycles,
            "feedback_control_cycles": self.feedback_control_cycles,
            "input_restart_cycles": self.input_restart_cycles,
            "max_delta_fifo_occupancy": self.max_delta_fifo_occupancy,
        }


def run_edgedrnn_full_event(
    workload: EdgeDRNNWorkload,
    hardware: EdgeDRNNHardware = EdgeDRNNHardware(),
    *,
    trace_enabled: bool = False,
) -> dict[str, Any]:
    """Run an EdgeDRNN workload and return auditable event/resource counts."""

    column_bytes = 3 * workload.hidden_size * hardware.weight_bytes_per_element
    if column_bytes % hardware.weight_beat_bytes:
        raise ValueError("an EdgeDRNN weight column must contain whole physical bus beats")
    if workload.hidden_size % hardware.pe_count:
        raise ValueError("hidden_size must be divisible by the EdgeDRNN PE count")

    kernel = EventKernel(trace_enabled=trace_enabled)
    weight_memory = BandwidthQueuedMemory(
        "edgedrnn_weight_port",
        latency_ps=0,
        bandwidth_bytes_per_ps=hardware.weight_bandwidth_bytes_per_ps,
        max_outstanding=1,
    )
    mac = StreamingMac(
        "edgedrnn_streaming_mac",
        pe_count=hardware.pe_count,
        cycle_ps=hardware.cycle_ps,
        fifo_depth=hardware.weight_fifo_depth,
    )
    controller = _EdgeDRNNController(
        name="edgedrnn_controller",
        hardware=hardware,
        workload=workload,
        weight_memory=weight_memory,
        mac=mac,
    )
    kernel.register(weight_memory)
    kernel.register(mac)
    kernel.register(controller)
    controller.start(kernel)
    makespan_ps = kernel.run(require_tokens=(controller.done_token,))
    trace_kind_counts = (
        {}
        if kernel.trace is None
        else dict(Counter(record.kind for record in kernel.trace.records))
    )

    if workload.active_columns_by_layer_by_timestep:
        expected_active_total = sum(
            sum(counts) for counts in workload.active_columns_by_layer_by_timestep
        )
        expected_active_x = None
        expected_active_h = None
    elif workload.active_total_columns_by_timestep:
        expected_active_total = sum(workload.active_total_columns_by_timestep)
        expected_active_x = None
        expected_active_h = None
    else:
        expected_active_x = workload.active_x_columns * workload.timesteps
        expected_active_h = workload.active_h_columns * workload.timesteps
        expected_active_total = expected_active_x + expected_active_h
    expected_weight_bytes = (
        expected_active_total
        * 3
        * workload.hidden_size
        * hardware.weight_bytes_per_element
    )
    expected_beats = expected_active_total * (column_bytes // hardware.weight_beat_bytes)
    return {
        "makespan_ps": makespan_ps,
        "mean_timestep_ps": makespan_ps / workload.timesteps,
        "timestep_makespans_ps": controller.timestep_makespans_ps,
        "hardware": {
            "clock_hz": hardware.clock_hz,
            "cycle_ps": hardware.cycle_ps,
            "pe_count": hardware.pe_count,
            "weight_port_bits": hardware.weight_port_bits,
            "weight_precision_bits": hardware.weight_precision_bits,
            "activation_precision_bits": hardware.activation_precision_bits,
            "weight_bandwidth_bytes_per_second": (
                hardware.weight_bandwidth_bytes_per_second
            ),
            "delta_fifo_depth": hardware.delta_fifo_depth,
            "weight_fifo_depth": hardware.weight_fifo_depth,
        },
        "workload": {
            "layers": workload.layers,
            "input_size": workload.input_size,
            "hidden_size": workload.hidden_size,
            "timesteps": workload.timesteps,
            "active_x_columns_per_timestep": workload.active_x_columns,
            "active_h_columns_per_timestep": workload.active_h_columns,
            "active_total_columns_by_timestep": list(
                workload.active_total_columns_by_timestep
            ),
            "active_columns_by_layer_by_timestep": [
                list(counts) for counts in workload.active_columns_by_layer_by_timestep
            ],
            "schedule_contract": workload.schedule_contract,
        },
        "events": {
            "scanned_elements": controller.scanned_elements,
            "scanner_stall_ps": controller.scanner_stall_ps,
            "active_x_columns": controller.active_x_columns,
            "active_h_columns": controller.active_h_columns,
            "weight_bytes": controller.weight_bytes,
            "weight_beats": controller.weight_beats,
            "completed_mac_beats": controller.completed_mac_beats,
            "activation_cycles": controller.activation_cycles,
            "feedback_control_cycles": controller.feedback_control_cycles,
            "input_restart_cycles": controller.input_restart_cycles,
        },
        "resources": {
            "weight_port_busy_ps": weight_memory.busy_ps,
            "mac_busy_ps": mac.busy_ps,
            "mac_queue_stalls": mac.queue_stalls,
            "max_weight_fifo_occupancy": mac.max_queue_occupancy,
            "max_delta_fifo_occupancy": controller.max_delta_fifo_occupancy,
        },
        "conservation": {
            "expected_active_x_columns": expected_active_x,
            "expected_active_h_columns": expected_active_h,
            "expected_active_columns": expected_active_total,
            "expected_weight_bytes": expected_weight_bytes,
            "expected_weight_beats": expected_beats,
            "active_columns_exact": (
                controller.active_x_columns + controller.active_h_columns
                == expected_active_total
            ),
            "active_x_columns_exact": (
                None
                if expected_active_x is None
                else controller.active_x_columns == expected_active_x
            ),
            "active_h_columns_exact": (
                None
                if expected_active_h is None
                else controller.active_h_columns == expected_active_h
            ),
            "weight_bytes_exact": controller.weight_bytes == expected_weight_bytes,
            "weight_beats_exact": controller.weight_beats == expected_beats,
            "mac_beats_exact": controller.completed_mac_beats == expected_beats,
            "mac_weight_elements_exact": (
                mac.processed_weight_elements * hardware.weight_bytes_per_element
                == expected_weight_bytes
            ),
        },
        "kernel": {
            "component_names": list(kernel.component_names),
            "peak_tokens": kernel.peak_token_count,
            "retired_tokens": kernel.retired_token_count,
            "trace_records": 0 if kernel.trace is None else len(kernel.trace.records),
            "trace_kind_counts": trace_kind_counts,
        },
    }
