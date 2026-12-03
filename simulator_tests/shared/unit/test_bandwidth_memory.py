from __future__ import annotations

import pytest

from tvsim_core.memory.bandwidth_modeled import BandwidthModeledMemory, BandwidthQueuedMemory
from tvsim_core.memory.interface import MemoryRequest
from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel


def test_bandwidth_memory_defaults_to_fixed_latency_when_bw_none() -> None:
    kernel = EventKernel()
    backend = BandwidthModeledMemory("lpddr5", latency_ps=500, max_outstanding=4)
    kernel.register(backend)
    # Large request, but bandwidth is None → pure fixed latency.
    req = MemoryRequest("r0", 0, 1_000_000)
    assert isinstance(backend.try_accept(req, 0, kernel), Accepted)
    kernel.run(require_tokens=("lpddr5:r0",))
    assert kernel.token("lpddr5:r0").produced_at_ps == 500


def test_bandwidth_memory_size_dependent_latency() -> None:
    kernel = EventKernel()
    # bandwidth = 1000 bytes/ps → 10000 bytes takes 10 ps.
    # fixed latency = 5 ps. max(5, 10) = 10 ps.
    backend = BandwidthModeledMemory("lpddr5", latency_ps=5, max_outstanding=4, bandwidth_bytes_per_ps=1000.0)
    kernel.register(backend)
    req = MemoryRequest("r0", 0, 10_000)
    assert isinstance(backend.try_accept(req, 0, kernel), Accepted)
    kernel.run(require_tokens=("lpddr5:r0",))
    assert kernel.token("lpddr5:r0").produced_at_ps == 10


def test_bandwidth_memory_fixed_latency_dominates_for_small_requests() -> None:
    kernel = EventKernel()
    # bandwidth = 1000 bytes/ps → 100 bytes takes 0.1 ps → ceil = 1 ps.
    # fixed latency = 100 ps. max(100, 1) = 100 ps.
    backend = BandwidthModeledMemory("lpddr5", latency_ps=100, max_outstanding=4, bandwidth_bytes_per_ps=1000.0)
    kernel.register(backend)
    req = MemoryRequest("r0", 0, 100)
    assert isinstance(backend.try_accept(req, 0, kernel), Accepted)
    kernel.run(require_tokens=("lpddr5:r0",))
    assert kernel.token("lpddr5:r0").produced_at_ps == 100


def test_bandwidth_memory_backpressure_returns_retry() -> None:
    kernel = EventKernel()
    backend = BandwidthModeledMemory("lpddr5", latency_ps=100, max_outstanding=1, bandwidth_bytes_per_ps=1000.0)
    kernel.register(backend)
    assert isinstance(backend.try_accept(MemoryRequest("r0", 0, 100), 0, kernel), Accepted)
    retry = backend.try_accept(MemoryRequest("r1", 100, 100), 0, kernel)
    assert isinstance(retry, Retry)
    kernel.run(require_tokens=(retry.wakeup_token,))
    assert kernel.token(retry.wakeup_token).ready


def test_bandwidth_memory_rejects_invalid_bandwidth() -> None:
    with pytest.raises(ValueError, match="bandwidth"):
        BandwidthModeledMemory("lpddr5", latency_ps=100, bandwidth_bytes_per_ps=-1.0)


def test_bandwidth_memory_hb_wmem_faster_than_lpddr5_for_large_transfer() -> None:
    """The core 3D advantage: same large weight fetch is faster on HB-WMEM."""
    # 200 MB weight fetch.
    size = 200 * 1024 * 1024
    # LPDDR5: 60 GB/s = 60 B/ns = 0.06 B/ps
    lpddr5 = BandwidthModeledMemory("lpddr5", latency_ps=100, max_outstanding=4, bandwidth_bytes_per_ps=0.06)
    # HB-WMEM: 300 GB/s = 300 B/ns = 0.3 B/ps (5x higher)
    hb_wmem = BandwidthModeledMemory("hb_wmem", latency_ps=100, max_outstanding=4, bandwidth_bytes_per_ps=0.3)

    k1 = EventKernel(); k1.register(lpddr5)
    k2 = EventKernel(); k2.register(hb_wmem)

    lpddr5.try_accept(MemoryRequest("r0", 0, size), 0, k1)
    hb_wmem.try_accept(MemoryRequest("r0", 0, size), 0, k2)

    k1.run(require_tokens=("lpddr5:r0",))
    k2.run(require_tokens=("hb_wmem:r0",))

    lpddr5_latency = k1.token("lpddr5:r0").produced_at_ps
    hb_wmem_latency = k2.token("hb_wmem:r0").produced_at_ps

    # LPDDR5: max(100, 200MB / 0.06 B/ps) = max(100, ~3.5e9) = ~3.5e9 ps = ~3.5 ms
    # HB-WMEM: max(100, 200MB / 0.3 B/ps) = max(100, ~6.99e8) = ~6.99e8 ps = ~0.7 ms
    assert hb_wmem_latency < lpddr5_latency
    speedup = lpddr5_latency / hb_wmem_latency
    assert 4.5 < speedup < 5.5  # ~5x bandwidth ratio


# ---- BandwidthQueuedMemory tests ----


def test_bw_queue_serializes_requests() -> None:
    """Two simultaneous requests should complete sequentially, not in parallel."""
    kernel = EventKernel()
    # BW = 1000 B/ps → 10000 bytes takes 10 ps each.
    backend = BandwidthQueuedMemory("lpddr5", latency_ps=1, bandwidth_bytes_per_ps=1000.0)
    kernel.register(backend)
    # Issue two requests at t=0.
    backend.try_accept(MemoryRequest("r0", 0, 10_000), 0, kernel)
    backend.try_accept(MemoryRequest("r1", 100, 10_000), 0, kernel)
    kernel.run(require_tokens=("lpddr5:r0", "lpddr5:r1"))
    # r0: starts at 0, takes 10 ps → completes at 10.
    # r1: starts at 10 (after r0), takes 10 ps → completes at 20.
    assert kernel.token("lpddr5:r0").produced_at_ps == 10
    assert kernel.token("lpddr5:r1").produced_at_ps == 20


def test_bw_queue_hb_wmem_faster_contention_relief() -> None:
    """3D advantage via contention relief: in 2D, weights and activations
    share LPDDR5 BW (serialized). In 3D, weights go to separate HB-WMEM queue."""
    size = 100_000  # 100 KB each
    bw = 100.0  # 100 B/ps → 100000 bytes takes 1000 ps

    # 2D: both weights and activations through LPDDR5 (single queue).
    lpddr5_2d = BandwidthQueuedMemory("lpddr5", latency_ps=1, bandwidth_bytes_per_ps=bw)
    k2d = EventKernel(); k2d.register(lpddr5_2d)
    lpddr5_2d.try_accept(MemoryRequest("act", 0, size), 0, k2d)   # activation
    lpddr5_2d.try_accept(MemoryRequest("wt", size, size), 0, k2d)  # weight
    k2d.run(require_tokens=("lpddr5:act", "lpddr5:wt"))
    # Both serialized: act=1000ps, wt starts at 1000, completes at 2000.
    last_2d = max(k2d.token("lpddr5:act").produced_at_ps, k2d.token("lpddr5:wt").produced_at_ps)

    # 3D: activation through LPDDR5, weight through HB-WMEM (5x BW).
    lpddr5_3d = BandwidthQueuedMemory("lpddr5", latency_ps=1, bandwidth_bytes_per_ps=bw)
    hb_wmem_3d = BandwidthQueuedMemory("hb_wmem", latency_ps=1, bandwidth_bytes_per_ps=bw * 5)
    k3d = EventKernel(); k3d.register(lpddr5_3d); k3d.register(hb_wmem_3d)
    lpddr5_3d.try_accept(MemoryRequest("act", 0, size), 0, k3d)
    hb_wmem_3d.try_accept(MemoryRequest("wt", size, size), 0, k3d)
    k3d.run(require_tokens=("lpddr5:act", "hb_wmem:wt"))
    # act=1000ps (LPDDR5), wt=200ps (HB-WMEM 5x). They run in parallel.
    last_3d = max(k3d.token("lpddr5:act").produced_at_ps, k3d.token("hb_wmem:wt").produced_at_ps)

    # 3D should be faster: max(1000, 200) = 1000 < 2000.
    assert last_3d < last_2d
    assert last_3d == 1000  # activation dominates
    assert last_2d == 2000  # serialized


# ---- BandwidthQueuedMemory row-buffer model tests ----


def _lpddr5_row_buffer_backend(name: str = "lpddr5") -> BandwidthQueuedMemory:
    # LPDDR5-6400 x16: peak 12.8 GB/s, 16 banks, 2 KB rows.
    return BandwidthQueuedMemory(
        name,
        latency_ps=23750,
        bandwidth_bytes_per_ps=12.8e9 / 1e12,
        row_size_bytes=2048,
        num_banks=16,
        row_miss_penalty_ps=37500,
        transaction_bytes=32,
        column_gap_ps=2500,
    )


def test_row_buffer_disabled_matches_aggregate_single_fifo() -> None:
    """row_size_bytes=0 selects the aggregate single-FIFO model."""
    aggregate = BandwidthQueuedMemory("m", latency_ps=100, bandwidth_bytes_per_ps=1000.0)
    rb = BandwidthQueuedMemory(
        "m", latency_ps=100, bandwidth_bytes_per_ps=1000.0,
        row_size_bytes=0, num_banks=16, row_miss_penalty_ps=999999,
    )
    k1 = EventKernel(); k1.register(aggregate)
    k2 = EventKernel(); k2.register(rb)
    aggregate.try_accept(MemoryRequest("r0", 0, 50_000), 0, k1)
    rb.try_accept(MemoryRequest("r0", 0, 50_000), 0, k2)
    k1.run(require_tokens=("m:r0",))
    k2.run(require_tokens=("m:r0",))
    assert k1.token("m:r0").produced_at_ps == k2.token("m:r0").produced_at_ps


def test_row_buffer_single_request_hits_peak_bandwidth() -> None:
    """A single large request is capped by the data bus, not bank parallelism."""
    mem = _lpddr5_row_buffer_backend()
    k = EventKernel(); k.register(mem)
    sz = 1024 * 1024  # 1 MB
    mem.try_accept(MemoryRequest("r0", 0, sz), 0, k)
    k.run(require_tokens=("lpddr5:r0",))
    # bytes/ps * 1e12 = B/s; / 1e9 = GB/s.
    eff_gbps = sz / k.now_ps * 1e12 / 1e9
    # 1 MB / 12.8 GB/s = 81.92 us is the bus floor; column pipeline adds ~13%.
    assert 10.0 < eff_gbps <= 12.8 + 0.1  # near peak, never above


def test_row_buffer_bank_parallelism_does_not_exceed_peak() -> None:
    """Many banks must not push throughput above the peak data-bus bandwidth."""
    mem = _lpddr5_row_buffer_backend()
    k = EventKernel(); k.register(mem)
    total = 0
    toks = []
    for i in range(16):
        sz = 64 * 1024
        total += sz
        req = MemoryRequest(f"r{i}", i * 64 * 1024, sz)
        mem.try_accept(req, 0, k)
        toks.append(f"lpddr5:r{i}")
    k.run(require_tokens=tuple(toks))
    eff_gbps = total / k.now_ps * 1e12 / 1e9
    assert eff_gbps <= 12.8 + 0.1  # never exceeds peak


def test_row_buffer_random_access_slower_than_sequential() -> None:
    """Scattered addresses (high row-miss) should be slower than contiguous."""
    mem_seq = _lpddr5_row_buffer_backend()
    mem_rand = _lpddr5_row_buffer_backend()
    k1 = EventKernel(); k1.register(mem_seq)
    k2 = EventKernel(); k2.register(mem_rand)
    sz = 4 * 1024  # 4 KB requests → 2 rows each
    n = 64
    toks = []
    for i in range(n):
        mem_seq.try_accept(MemoryRequest(f"r{i}", i * sz, sz), 0, k1)
        # Spread across distant rows to force row misses.
        mem_rand.try_accept(MemoryRequest(f"r{i}", i * 0x100000, sz), 0, k2)
        toks.append(f"lpddr5:r{i}")
    k1.run(require_tokens=tuple(toks))
    k2.run(require_tokens=tuple(toks))
    # Random should be no faster than sequential (miss penalty applies).
    assert k2.now_ps >= k1.now_ps
    assert mem_rand.row_misses >= mem_seq.row_misses


def test_row_buffer_snapshot_reports_hit_miss_stats() -> None:
    mem = _lpddr5_row_buffer_backend()
    k = EventKernel(); k.register(mem)
    # Two requests to the same row → second is a hit.
    mem.try_accept(MemoryRequest("r0", 0, 32), 0, k)
    mem.try_accept(MemoryRequest("r1", 64, 32), 0, k)
    k.run(require_tokens=("lpddr5:r0", "lpddr5:r1"))
    snap = mem.snapshot()
    assert snap["row_size_bytes"] == 2048
    assert snap["num_banks"] == 16
    assert snap["row_cold"] == 1
    assert snap["row_hits"] == 1
    assert snap["row_misses"] == 0
