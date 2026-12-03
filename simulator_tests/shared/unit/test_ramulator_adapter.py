from __future__ import annotations

from tvsim_core.memory.interface import MemoryRequest
from tvsim_core.memory.ramulator import RamulatorMemory, create_public_lpddr5_simulation
from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel


class FakeRamulator:
    def __init__(self, capacity=1, latency=3):
        self.capacity = capacity
        self.latency = latency
        self.cycle = 0
        self.requests = {}
        self.done = []

    @property
    def pending(self):
        return len(self.requests)

    def try_send(self, request_id, address, is_write, source_id, size_bytes):
        if len(self.requests) >= self.capacity:
            return False
        self.requests[request_id] = {
            "request_id": request_id,
            "arrive": self.cycle,
            "depart": self.cycle + self.latency,
            "type_id": int(is_write),
            "source_id": source_id,
            "size_bytes": size_bytes,
        }
        return True

    def tick(self, cycles=1):
        self.cycle += cycles
        for request_id, request in list(self.requests.items()):
            if request["depart"] <= self.cycle:
                self.done.append(request)
                del self.requests[request_id]

    def take_completions(self):
        result, self.done = self.done, []
        return result


def test_ramulator_completion_enters_event_kernel() -> None:
    kernel = EventKernel()
    backend = RamulatorMemory("lpddr5", FakeRamulator(), memory_cycle_ps=500)
    kernel.register(backend)
    request = MemoryRequest("r0", 0x1000, 64)
    assert isinstance(backend.try_accept(request, 0, kernel), Accepted)
    kernel.run(require_tokens=("lpddr5:r0",))
    assert kernel.token("lpddr5:r0").produced_at_ps == 1500
    assert backend.completed[0].depart == 3


def test_ramulator_backpressure_returns_credit_token() -> None:
    kernel = EventKernel()
    backend = RamulatorMemory("lpddr5", FakeRamulator(), memory_cycle_ps=1000)
    kernel.register(backend)
    assert isinstance(backend.try_accept(MemoryRequest("r0", 0, 64), 0, kernel), Accepted)
    retry = backend.try_accept(MemoryRequest("r1", 64, 64), 0, kernel)
    assert isinstance(retry, Retry)
    kernel.run(require_tokens=(retry.wakeup_token,))
    assert kernel.token(retry.wakeup_token).ready


def test_hbf_proxy_must_be_named_as_proxy() -> None:
    try:
        RamulatorMemory(
            "weights",
            FakeRamulator(),
            memory_cycle_ps=1000,
            technology="HBF",
            proxy=True,
        )
    except ValueError as error:
        assert "proxy" in str(error)
    else:
        raise AssertionError("HBF proxy was mislabeled as command-accurate HBF")


def test_real_ramulator_lpddr5_external_request() -> None:
    simulation = create_public_lpddr5_simulation()
    kernel = EventKernel()
    backend = RamulatorMemory(
        "real_lpddr5",
        simulation,
        memory_cycle_ps=1250,
        technology="LPDDR5",
    )
    kernel.register(backend)
    request = MemoryRequest("read0", 0x1000, simulation.transaction_bytes)
    assert isinstance(backend.try_accept(request, 0, kernel), Accepted)
    kernel.run(require_tokens=("real_lpddr5:read0",))
    assert backend.completed[0].arrive == 0
    assert backend.completed[0].depart > backend.completed[0].arrive
    assert kernel.token("real_lpddr5:read0").produced_at_ps == (
        backend.completed[0].depart * 1250
    )
    simulation.finalize()


def test_collect_command_stats_reports_row_hits_and_requests() -> None:
    simulation = create_public_lpddr5_simulation()
    tx = simulation.transaction_bytes
    for i in range(8):
        simulation.try_send(f"r{i}", i * tx, False, 0, tx)
    while simulation.pending:
        simulation.tick(1)
    simulation.take_completions()
    backend = RamulatorMemory("lpddr5", simulation, memory_cycle_ps=1250)
    stats = backend.collect_command_stats()
    assert stats["num_read_reqs"] == 8
    assert stats["row_hits"] + stats["row_misses"] + stats["row_conflicts"] == 8
    assert "read_latency" in backend.command_metrics
    simulation.finalize()


def test_collect_command_stats_is_noop_on_fake_without_stats() -> None:
    backend = RamulatorMemory("lpddr5", FakeRamulator(), memory_cycle_ps=500)
    assert backend.collect_command_stats() == {}
    assert backend.command_metrics == {}
