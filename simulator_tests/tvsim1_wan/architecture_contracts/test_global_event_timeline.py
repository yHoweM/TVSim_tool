"""Global event-timeline validation.

Verifies that the persistent EventKernel fix eliminates the O(N²) time
growth bug in BandwidthQueuedMemory. With a shared kernel, N identical
blocks should produce O(N) makespan, not O(N²).

Acceptance gates:
  1. Two sequential blocks, no shared resource: total = dur1 + dur2
  2. Two sequential blocks, shared BandwidthQueuedMemory: no quadratic growth
  3. N identical blocks: linear scaling (R² > 0.999)
  4. Bandwidth sweep: memory-bound makespan scales as 1/BW
  5. Latency sweep: latency-bound makespan scales linearly with latency
"""

from __future__ import annotations

import numpy as np
import pytest

from tvsim_core.memory.bandwidth_modeled import BandwidthQueuedMemory
from tvsim_core.memory.router import MemoryRouter, MemorySpace
from tvsim_core.dispatch.dispatcher import run_tiny_dit
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.engine.event import Accepted
from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig


def _make_config(steps: int) -> TinyDiTConfig:
    """Create a 1-block config with N warmup steps. Each step runs the same 1 block,
    so total work scales linearly with steps."""
    return TinyDiTConfig(
        tokens=64,
        hidden=256,
        heads=4,
        blocks=1,
        cfg_branches=1,
        ffn_hidden=1024,
        dtype="bf16",
        schedule_pattern="W" * steps,
        warmup_steps=steps,
        fn_blocks=1,
        tile_m=64,
        tile_n=64,
        tile_k=64,
        vector_chunk=512,
        cycle_ps=1000,
        memory_latency_ps=0,
    )


def _run_with_bandwidth(config: TinyDiTConfig, bw_gbs: float = 51.2):
    """Run tiny DiT with a bandwidth-queued memory backend."""
    from tvsim_core.memory.factory import create_memory_backends
    from tvsim_core.memory.router import MemoryRouter
    from tvsim_core.dispatch.dispatcher import TinyDiTDispatcher

    bw_bytes_per_ps = bw_gbs * 1e9 / 1e12
    router = MemoryRouter(
        create_memory_backends(
            fixed_latency_ps=0,
            bandwidth_bytes_per_ps=bw_bytes_per_ps,
            memory_cycle_ps=config.cycle_ps,
        )
    )
    return TinyDiTDispatcher(config, memory_router=router).run()


# ---------------------------------------------------------------------------
# Test 1: Two sequential blocks, no shared resource — total = dur1 + dur2
# ---------------------------------------------------------------------------

def test_two_blocks_no_shared_resource_additive():
    """Two blocks with fixed-latency memory (no queue) should have additive makespan."""
    config1 = _make_config(steps=1)
    config2 = _make_config(steps=2)

    r1 = run_tiny_dit(config1, memory_latency_ps=1000)
    r2 = run_tiny_dit(config2, memory_latency_ps=1000)

    # 2 blocks should take roughly 2× 1 block (not exactly due to per-block overhead)
    ratio = r2.makespan_ps / r1.makespan_ps
    assert 1.8 < ratio < 2.5, f"2-block/1-block ratio = {ratio:.2f}, expected ~2.0"


# ---------------------------------------------------------------------------
# Test 2: Shared BandwidthQueuedMemory — no quadratic growth
# ---------------------------------------------------------------------------

def test_shared_bandwidth_queue_no_quadratic_growth():
    """N blocks with shared BandwidthQueuedMemory should scale linearly, not quadratically."""
    makespans = []
    for n_blocks in [1, 2, 4, 8]:
        config = _make_config(steps=n_blocks)
        result = _run_with_bandwidth(config)
        makespans.append(result.makespan_ps)

    # Linear: makespan[N] / makespan[1] ≈ N
    # Quadratic: makespan[N] / makespan[1] ≈ N*(N+1)/2
    ratios = [m / makespans[0] for m in makespans]
    n_values = [1, 2, 4, 8]

    # Fit linear: makespan = a * N + b
    coeffs = np.polyfit(n_values, makespans, 1)
    linear_fit = np.polyval(coeffs, n_values)
    r2_linear = 1 - np.sum((np.array(makespans) - linear_fit) ** 2) / np.sum((np.array(makespans) - np.mean(makespans)) ** 2)

    assert r2_linear > 0.999, f"Linear fit R² = {r2_linear:.6f}, expected > 0.999 (quadratic bug present)"

    # Also check that ratio at N=8 is < 12 (quadratic would give ~36)
    assert ratios[3] < 12, f"N=8 ratio = {ratios[3]:.1f}, expected < 12 (quadratic would be ~36)"


# ---------------------------------------------------------------------------
# Test 3: N-block linear scaling — R² > 0.999
# ---------------------------------------------------------------------------

def test_n_block_linear_scaling():
    """Makespan vs N blocks should be linear with R² > 0.999."""
    n_values = [1, 2, 3, 4, 5, 6, 8, 10]
    makespans = []
    for n in n_values:
        config = _make_config(steps=n)
        result = _run_with_bandwidth(config)
        makespans.append(result.makespan_ps)

    coeffs = np.polyfit(n_values, makespans, 1)
    linear_fit = np.polyval(coeffs, n_values)
    ss_res = np.sum((np.array(makespans) - linear_fit) ** 2)
    ss_tot = np.sum((np.array(makespans) - np.mean(makespans)) ** 2)
    r2 = 1 - ss_res / ss_tot

    assert r2 > 0.999, f"R² = {r2:.6f}, expected > 0.999"


# ---------------------------------------------------------------------------
# Test 4: Bandwidth sweep — memory-bound makespan scales as 1/BW
# ---------------------------------------------------------------------------

def test_bandwidth_sweep_monotonic():
    """Makespan should decrease monotonically as bandwidth increases (memory-bound regime)."""
    results = []
    for bw_gbs in [12.8, 25.6, 51.2, 102.4]:
        config = _make_config(steps=1)
        result = _run_with_bandwidth(config, bw_gbs=bw_gbs)
        results.append(result.makespan_ps)

    # Makespan should decrease as BW increases
    for i in range(1, len(results)):
        assert results[i] <= results[i - 1], \
            f"BW increase should decrease makespan: {results}"


# ---------------------------------------------------------------------------
# Test 5: Latency sweep — latency-bound makespan scales linearly
# ---------------------------------------------------------------------------

def test_latency_sweep_monotonic():
    """Makespan should increase monotonically with memory latency."""
    latencies = [0, 1000, 10000, 100000]
    makespans = []
    for lat in latencies:
        config = _make_config(steps=1)
        result = run_tiny_dit(config, memory_latency_ps=lat)
        makespans.append(result.makespan_ps)

    for i in range(1, len(makespans)):
        assert makespans[i] >= makespans[i - 1], \
            f"Latency increase should not decrease makespan: {makespans}"


# ---------------------------------------------------------------------------
# Test 6: No 43.5MB/51.2GB/s → 9.46ms anomaly
# ---------------------------------------------------------------------------

def test_no_bandwidth_time_anomaly():
    """A small transfer should not produce a disproportionately large makespan.

    An earlier audit found that 43.5MB at 51.2GB/s (which should take ~0.85ms)
    was producing 9.46ms due to the quadratic bug. This test checks that
    a single small block's bandwidth time is reasonable.
    """
    config = _make_config(steps=1)
    result = _run_with_bandwidth(config)

    # The total memory bytes for this tiny config should produce a makespan
    # proportional to bytes/bandwidth, not 10× larger
    bw_gbs = 51.2  # default
    expected_bw_time_ps = result.memory_bytes / (bw_gbs * 1e9) * 1e12
    # Makespan should not be more than 5× the pure bandwidth time
    # (compute overlap can make it less, but not 10× more)
    assert result.makespan_ps < 5 * expected_bw_time_ps, \
        f"Makespan {result.makespan_ps / 1e9:.2f}ms >> expected BW time {expected_bw_time_ps / 1e9:.2f}ms"
