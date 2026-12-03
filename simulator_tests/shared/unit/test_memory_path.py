from __future__ import annotations

from tvsim_core.arch.dma import DMAEngine
from tvsim_core.arch.noc import CreditNoC
from tvsim_core.arch.sram import BankedSRAM
from tvsim_core.arch.register_file import RegisterFile
from tvsim_core.memory.fixed_latency import FixedLatencyMemory
from tvsim_core.memory.interface import MemoryRequest, MemorySpace
from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.engine.stalls import StallTracker


def register(kernel: EventKernel, *components) -> None:
    for component in components:
        kernel.register(component)


def test_dma_splits_tail_burst() -> None:
    backend = FixedLatencyMemory("dram", latency_ps=10, max_outstanding=4)
    dma = DMAEngine("dma", backend, burst_bytes=16, max_outstanding=2)
    request = MemoryRequest(
        "transfer",
        address=0x100,
        size_bytes=40,
        memory_space=MemorySpace.HB_WMEM,
    )

    bursts = dma.split_request(request)

    assert [(item.address, item.size_bytes) for item in bursts] == [
        (0x100, 16),
        (0x110, 16),
        (0x120, 8),
    ]
    assert {item.memory_space for item in bursts} == {MemorySpace.HB_WMEM}


def test_dma_split_respects_burst_boundaries() -> None:
    backend = FixedLatencyMemory("dram", latency_ps=10, max_outstanding=4)
    dma = DMAEngine("dma", backend, burst_bytes=16, max_outstanding=2)

    bursts = dma.split_request(MemoryRequest("unaligned", address=0x108, size_bytes=24))

    assert [(item.address, item.size_bytes) for item in bursts] == [
        (0x108, 8),
        (0x110, 16),
    ]


def test_dma_queue_and_downstream_backpressure_are_real_retries() -> None:
    kernel = EventKernel()
    stalls = StallTracker()
    backend = FixedLatencyMemory("dram", latency_ps=10, max_outstanding=1)
    dma = DMAEngine(
        "dma",
        backend,
        burst_bytes=16,
        max_outstanding=2,
        queue_depth=1,
        stall_tracker=stalls,
    )
    register(kernel, backend, dma)

    first = MemoryRequest("first", 0, 32, completion_token="first-done")
    second = MemoryRequest("second", 64, 16)
    assert isinstance(dma.try_accept(first, 0, kernel), Accepted)
    assert isinstance(dma.try_accept(second, 0, kernel), Retry)

    kernel.run(require_tokens=("first-done",))
    assert stalls.count("dma-queue-full") == 1
    assert stalls.count("outstanding-full") > 0
    assert kernel.token("first-done").produced_at_ps == 20

    issue_times = [
        record.time_ps
        for record in kernel.trace.records
        if record.target == "dma" and record.kind == "dma_issue"
    ]
    assert issue_times == [0, 10]


def test_dma_outstanding_limit_is_shared_across_active_transfers() -> None:
    kernel = EventKernel()
    backend = FixedLatencyMemory("dram", latency_ps=10, max_outstanding=8)
    dma = DMAEngine(
        "dma",
        backend,
        burst_bytes=16,
        max_outstanding=1,
        queue_depth=3,
    )
    register(kernel, backend, dma)

    for index in range(3):
        accepted = dma.try_accept(
            MemoryRequest(
                f"transfer{index}",
                index * 16,
                16,
                completion_token=f"transfer{index}.done",
            ),
            0,
            kernel,
        )
        assert isinstance(accepted, Accepted)

    kernel.run(
        require_tokens=("transfer0.done", "transfer1.done", "transfer2.done")
    )

    assert [
        kernel.token(f"transfer{index}.done").produced_at_ps for index in range(3)
    ] == [10, 20, 30]


def test_noc_credit_is_held_until_return() -> None:
    kernel = EventKernel()
    sram = BankedSRAM("sram", 1024, num_banks=2, latency_ps=10, interleave_bytes=16)
    noc = CreditNoC("noc", sram, credits=1, latency_ps=2)
    register(kernel, sram, noc)

    first = MemoryRequest("a", 0, 16, completion_token="a-done")
    second = MemoryRequest("b", 16, 16)
    accepted = noc.try_accept(first, 0, kernel)
    blocked = noc.try_accept(second, 0, kernel)

    assert isinstance(accepted, Accepted)
    assert isinstance(blocked, Retry)
    assert blocked.reason == "no-credit"
    assert noc.available_credits == 0
    kernel.run(require_tokens=("a-done", blocked.wakeup_token))
    assert noc.available_credits == 1
    assert kernel.token("a-done").produced_at_ps == 12


def test_noc_link_width_serializes_payloads_even_with_free_credits() -> None:
    kernel = EventKernel()
    sram = BankedSRAM(
        "sram", 1024, num_banks=2, latency_ps=0, interleave_bytes=16
    )
    noc = CreditNoC(
        "noc",
        sram,
        credits=4,
        latency_ps=0,
        link_bytes_per_cycle=16,
        cycle_ps=10,
    )
    register(kernel, sram, noc)

    noc.try_accept(MemoryRequest("a", 0, 32, completion_token="a.done"), 0, kernel)
    noc.try_accept(MemoryRequest("b", 64, 32, completion_token="b.done"), 0, kernel)
    kernel.run(require_tokens=("a.done", "b.done"))

    assert kernel.token("a.done").produced_at_ps == 20
    assert kernel.token("b.done").produced_at_ps == 40
    assert noc.link_busy_ps == 40
    assert noc.transferred_bytes == 64


def test_same_sram_bank_serializes() -> None:
    kernel = EventKernel()
    sram = BankedSRAM("sram", 1024, num_banks=2, latency_ps=10, interleave_bytes=16)
    kernel.register(sram)

    assert isinstance(
        sram.try_accept(MemoryRequest("a", 0, 16, completion_token="a"), 0, kernel),
        Accepted,
    )
    assert isinstance(
        sram.try_accept(MemoryRequest("b", 32, 16, completion_token="b"), 0, kernel),
        Accepted,
    )
    kernel.run(require_tokens=("a", "b"))

    assert kernel.token("a").produced_at_ps == 10
    assert kernel.token("b").produced_at_ps == 20


def test_different_sram_banks_run_in_parallel() -> None:
    kernel = EventKernel()
    sram = BankedSRAM("sram", 1024, num_banks=2, latency_ps=10, interleave_bytes=16)
    kernel.register(sram)

    sram.try_accept(MemoryRequest("a", 0, 16, completion_token="a"), 0, kernel)
    sram.try_accept(MemoryRequest("b", 16, 16, completion_token="b"), 0, kernel)
    kernel.run(require_tokens=("a", "b"))

    assert kernel.token("a").produced_at_ps == 10
    assert kernel.token("b").produced_at_ps == 10


def test_sram_capacity_is_audited_and_bank_queue_failures_return_retry() -> None:
    kernel = EventKernel()
    sram = BankedSRAM(
        "sram",
        capacity_bytes=64,
        num_banks=1,
        latency_ps=10,
        bank_queue_depth=1,
        interleave_bytes=16,
    )
    kernel.register(sram)

    # Capacity is audited, not enforced: oversized requests are accepted and
    # counted (mirrors GlobalSRAM), not rejected.
    oversized = sram.try_accept(
        MemoryRequest("too-large", 48, 32, completion_token="big.done"), 0, kernel
    )
    assert isinstance(oversized, Accepted)
    assert sram.capacity_retry_count == 1

    sram.try_accept(MemoryRequest("held", 0, 16), 0, kernel)
    full = sram.try_accept(MemoryRequest("blocked", 16, 16), 0, kernel)
    assert isinstance(full, Retry)
    assert full.reason == "bank-queue-full"


def test_sram_aggregates_cross_bank_requests_per_bank() -> None:
    """Cross-bank requests are accepted and aggregated per bank.

    unaligned (bytes 8-23 over 16 B stripes): one stripe on each bank ->
    completes at 10 ps on both, token at 10.
    wrapped (bytes 0-47): accepted afterwards; bank 0 already busy until 10,
    two stripes -> completes at 30; bank 1 one stripe -> 20; the shared
    completion token fires at max = 30 ps.  Per-stripe submission of the
    same stripes would produce the same bank tails and the same token time.
    """
    kernel = EventKernel()
    sram = BankedSRAM("sram", 1024, num_banks=2, latency_ps=10, interleave_bytes=16)
    kernel.register(sram)

    unaligned = sram.try_accept(
        MemoryRequest("unaligned", 8, 16, completion_token="u.done"), 0, kernel
    )
    wrapped = sram.try_accept(
        MemoryRequest("wrapped", 0, 48, completion_token="w.done"), 0, kernel
    )

    assert isinstance(unaligned, Accepted)
    assert isinstance(wrapped, Accepted)

    kernel.run(require_tokens=("u.done", "w.done"))
    assert kernel.token("u.done").produced_at_ps == 10
    assert kernel.token("w.done").produced_at_ps == 30
    assert sram.read_bytes == 64


def test_single_bank_cross_stripe_request_charges_every_stripe() -> None:
    sram = BankedSRAM(
        "single_bank",
        capacity_bytes=4096,
        num_banks=1,
        latency_ps=7,
        bank_queue_depth=4,
        interleave_bytes=64,
    )
    kernel = EventKernel()
    kernel.register(sram)
    accepted = sram.try_accept(MemoryRequest("four_stripes", 0, 4 * 64), 0, kernel)

    assert isinstance(accepted, Accepted)
    assert kernel.run(require_tokens=(accepted.completion_token,)) == 4 * 7


def test_register_file_serializes_same_direction_and_overlaps_read_write() -> None:
    rf = RegisterFile(
        "rf",
        num_registers=32,
        register_bits=32,
        num_read_ports=2,
        num_write_ports=1,
        cycle_ps=10,
        max_outstanding=4,
    )
    kernel = EventKernel()
    kernel.register(rf)

    read_a = MemoryRequest("read_a", 0, 16, completion_token="read_a.done")
    read_b = MemoryRequest("read_b", 16, 16, completion_token="read_b.done")
    write = MemoryRequest(
        "write", 32, 16, is_write=True, completion_token="write.done"
    )
    rf.try_accept(read_a, 0, kernel)
    rf.try_accept(read_b, 0, kernel)
    rf.try_accept(write, 0, kernel)
    kernel.run(require_tokens=("read_a.done", "read_b.done", "write.done"))

    # Read bandwidth is 2 ports * 4 B = 8 B/cycle, so two 16 B reads
    # serialize to 20 ps then 40 ps.  The independent 4 B/cycle write path
    # runs concurrently and also completes at 40 ps.
    assert kernel.token("read_a.done").produced_at_ps == 20
    assert kernel.token("read_b.done").produced_at_ps == 40
    assert kernel.token("write.done").produced_at_ps == 40


def test_hand_calculated_end_to_end_cycles() -> None:
    """setup 3 + two waves * (SRAM 10 + NoC return 2) = 27 ps."""

    kernel = EventKernel()
    sram = BankedSRAM("sram", 1024, num_banks=2, latency_ps=10, interleave_bytes=16)
    noc = CreditNoC("noc", sram, credits=2, latency_ps=2)
    dma = DMAEngine(
        "dma",
        noc,
        burst_bytes=16,
        max_outstanding=2,
        setup_latency_ps=3,
    )
    register(kernel, sram, noc, dma)

    transfer = MemoryRequest("xfer", 0, 64, completion_token="xfer-done")
    assert isinstance(dma.try_accept(transfer, 0, kernel), Accepted)
    total_ps = kernel.run(require_tokens=("xfer-done",))

    assert total_ps == 27
    assert kernel.token("xfer-done").produced_at_ps == 27
    assert dma.snapshot()["outstanding_bursts"] == 0
    assert noc.available_credits == 2
