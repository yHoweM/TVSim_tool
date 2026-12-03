"""Live-bytes (in-flight occupancy) accounting for SRAM components."""

from __future__ import annotations

from tvsim_core.arch.sram import BankedSRAM
from tvsim_core.memory.global_sram import GlobalSRAM
from tvsim_core.memory.interface import MemoryRequest
from tvsim_core.engine.event import Accepted
from tvsim_core.engine.kernel import EventKernel


def test_banked_sram_live_bytes_tracks_accept_complete_window() -> None:
    kernel = EventKernel()
    # interleave 256: request a spans stripes 0-1 (cross-bank, both banks),
    # request b lands in stripe 2 (bank 0, queued behind a's bank-0 entry).
    sram = BankedSRAM("sram", 4096, num_banks=2, latency_ps=10, interleave_bytes=256)
    kernel.register(sram)

    a = MemoryRequest("a", 0, 512, is_write=True, completion_token="a.done")
    b = MemoryRequest("b", 512, 256, completion_token="b.done")
    assert isinstance(sram.try_accept(a, 0, kernel), Accepted)
    assert sram.live_bytes == 512
    assert sram.live_bytes_peak == 512
    assert sram.live_bytes_peak_ps == 0
    assert isinstance(sram.try_accept(b, 0, kernel), Accepted)
    assert sram.live_bytes == 768
    assert sram.live_write_bytes == 512
    assert sram.live_read_bytes == 256
    assert sram.live_bytes_peak == 768
    assert sram.live_bytes_peak_ps == 0

    # a's group completes at 10 ps (one stripe per bank); b completes at 20 ps.
    kernel.run(until_ps=10)
    assert kernel.token("a.done").ready
    assert sram.live_bytes == 256
    assert sram.live_write_bytes == 0
    assert sram.live_bytes_peak == 768

    kernel.run()
    assert kernel.token("b.done").ready
    assert sram.live_bytes == 0
    assert sram.live_read_bytes == 0
    assert sram.live_bytes_peak == 768

    snapshot = sram.snapshot()
    assert snapshot["live_bytes"] == 0
    assert snapshot["live_bytes_peak"] == 768
    assert snapshot["live_bytes_peak_ps"] == 0


def test_banked_sram_live_bytes_peak_records_later_accept_time() -> None:
    kernel = EventKernel()
    sram = BankedSRAM("sram", 4096, num_banks=2, latency_ps=10, interleave_bytes=256)
    kernel.register(sram)

    a = MemoryRequest("a", 0, 100, completion_token="a.done")
    assert isinstance(sram.try_accept(a, 0, kernel), Accepted)
    kernel.run()
    assert sram.live_bytes == 0
    assert sram.live_bytes_peak == 100

    # A later, larger residency moves the peak and its timestamp.
    b = MemoryRequest("b", 256, 300, completion_token="b.done")
    assert isinstance(sram.try_accept(b, kernel.now_ps, kernel), Accepted)
    assert sram.live_bytes_peak == 300
    assert sram.live_bytes_peak_ps == kernel.now_ps
    kernel.run()
    assert sram.live_bytes == 0


def test_global_sram_live_bytes_tracks_accept_complete_window() -> None:
    kernel = EventKernel()
    sram = GlobalSRAM(
        "gsram",
        capacity_bytes=1 << 20,
        bandwidth_bytes_per_ps=1.0,
        read_latency_ps=10,
        write_latency_ps=20,
        max_outstanding=8,
    )
    kernel.register(sram)

    # write a: service 20 + 100 = 120 ps; read b: service 10 + 50 = 60 ps.
    a = MemoryRequest("a", 0, 100, is_write=True, completion_token="a.done")
    b = MemoryRequest("b", 128, 50, completion_token="b.done")
    assert isinstance(sram.try_accept(a, 0, kernel), Accepted)
    assert isinstance(sram.try_accept(b, 0, kernel), Accepted)
    snapshot = sram.snapshot()
    assert snapshot["live_bytes"] == 150
    assert snapshot["live_bytes_peak"] == 150
    assert snapshot["live_bytes_peak_ps"] == 0
    assert snapshot["live_write_bytes"] == 100
    assert snapshot["live_read_bytes"] == 50

    kernel.run(until_ps=60)
    assert kernel.token("b.done").ready
    assert sram.snapshot()["live_bytes"] == 100

    kernel.run()
    assert kernel.token("a.done").ready
    final = sram.snapshot()
    assert final["live_bytes"] == 0
    assert final["live_bytes_peak"] == 150
