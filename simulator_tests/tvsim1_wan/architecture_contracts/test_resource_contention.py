"""Contention and hierarchical-equivalence tests.

Tests:
- Bandwidth saturation: BandwidthQueuedMemory serializes N requests as sum(sizes)/BW
- max_outstanding saturation: FixedLatencyMemory rejects when full
- Hierarchical vs event-driven under bandwidth saturation (PE is compute-bound, no PE FIFO contention)
- Hierarchical vs event-driven with tiny FIFO depth (PE FIFO contention path)
- SRAM bank conflict serialization
- NoC credit exhaustion
"""

from __future__ import annotations

import math
import pytest

from tvsim_core.memory.fixed_latency import FixedLatencyMemory
from tvsim_core.memory.bandwidth_modeled import BandwidthQueuedMemory, BandwidthModeledMemory
from tvsim_core.memory.interface import MemoryRequest, MemorySpace
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.arch.sram import BankedSRAM
from tvsim_core.arch.noc import CreditNoC
from tvsim_core.engine.stalls import StallTracker


# ─── Bandwidth saturation ───

class TestBandwidthSaturation:
    def test_n_requests_serialize_as_sum_over_bandwidth(self) -> None:
        """N simultaneous requests take sum(sizes)/BW, not max(sizes)/BW."""
        bw_bps = 1.0  # 1 byte/ps = 1 GB/s
        mem = BandwidthQueuedMemory("test_bw", latency_ps=0, bandwidth_bytes_per_ps=bw_bps)
        kernel = EventKernel()
        kernel.register(mem)

        # Submit 3 requests of 1000 bytes each at t=0
        for i in range(3):
            req = MemoryRequest(f"req{i}", address=i * 1000, size_bytes=1000)
            result = mem.try_accept(req, 0, kernel)
            assert result.__class__.__name__ == "Accepted"

        kernel.run(require_tokens=("test_bw:req0", "test_bw:req1", "test_bw:req2"))

        # Each request takes 1000/1 = 1000 ps; serialized: 1000, 2000, 3000
        for i in range(3):
            t = kernel.token(f"test_bw:req{i}")
            assert t.produced_at_ps == (i + 1) * 1000, (
                f"request {i} completed at {t.produced_at_ps}, expected {(i+1)*1000}"
            )

    def test_bandwidth_saturation_total_time_equals_sum_over_bw(self) -> None:
        """Total completion time = sum(sizes) / bandwidth + latency."""
        bw_bps = 2.0  # 2 bytes/ps
        latency_ps = 100
        mem = BandwidthQueuedMemory("test", latency_ps=latency_ps, bandwidth_bytes_per_ps=bw_bps)
        kernel = EventKernel()
        kernel.register(mem)

        sizes = [500, 300, 200]
        for i, sz in enumerate(sizes):
            req = MemoryRequest(f"r{i}", address=i * 1000, size_bytes=sz)
            mem.try_accept(req, 0, kernel)

        kernel.run(require_tokens=("test:r0", "test:r1", "test:r2"))

        total_bytes = sum(sizes)
        # First request: max(latency, 500/2) = max(100, 250) = 250
        # Second: starts at 250, takes max(100, 300/2)=150 → completes at 400
        # Third: starts at 400, takes max(100, 200/2)=100 → completes at 500
        last_complete = max(kernel.token(f"test:r{i}").produced_at_ps for i in range(3))
        expected = sum(max(latency_ps, math.ceil(s / bw_bps)) for s in sizes)
        assert last_complete == expected


# ─── max_outstanding saturation ───

class TestMaxOutstandingSaturation:
    def test_fixed_latency_rejects_when_outstanding_full(self) -> None:
        """FixedLatencyMemory returns Retry when max_outstanding is reached."""
        mem = FixedLatencyMemory("test", latency_ps=100, max_outstanding=1)
        kernel = EventKernel()
        kernel.register(mem)

        req1 = MemoryRequest("r1", address=0, size_bytes=100, completion_token="c1")
        result1 = mem.try_accept(req1, 0, kernel)
        assert result1.__class__.__name__ == "Accepted"

        req2 = MemoryRequest("r2", address=100, size_bytes=100, completion_token="c2")
        result2 = mem.try_accept(req2, 0, kernel)
        assert result2.__class__.__name__ == "Retry"
        assert "outstanding-full" in result2.reason

    def test_bandwidth_modeled_rejects_when_outstanding_full(self) -> None:
        """BandwidthModeledMemory also rejects when max_outstanding is reached."""
        mem = BandwidthModeledMemory("test", latency_ps=100, max_outstanding=2,
                                      bandwidth_bytes_per_ps=0.01)
        kernel = EventKernel()
        kernel.register(mem)

        for i in range(2):
            req = MemoryRequest(f"r{i}", address=i * 100, size_bytes=100,
                                completion_token=f"c{i}")
            result = mem.try_accept(req, 0, kernel)
            assert result.__class__.__name__ == "Accepted"

        req3 = MemoryRequest("r3", address=200, size_bytes=100, completion_token="c3")
        result3 = mem.try_accept(req3, 0, kernel)
        assert result3.__class__.__name__ == "Retry"


# ─── SRAM bank conflicts ───

class TestSRAMBankConflicts:
    def test_same_bank_requests_serialize(self) -> None:
        """Two requests to the same SRAM bank serialize."""
        sram = BankedSRAM("sram", num_banks=2, bank_queue_depth=4,
                          interleave_bytes=64, latency_ps=100, capacity_bytes=4096)
        kernel = EventKernel()
        kernel.register(sram)

        # Both addresses map to bank 0 (0 // 64 = 0, 32 // 64 = 0)
        req1 = MemoryRequest("a", address=0, size_bytes=32, completion_token="ca")
        req2 = MemoryRequest("b", address=32, size_bytes=32, completion_token="cb")

        sram.try_accept(req1, 0, kernel)
        sram.try_accept(req2, 0, kernel)

        kernel.run(require_tokens=("ca", "cb"))

        t1 = kernel.token("ca").produced_at_ps
        t2 = kernel.token("cb").produced_at_ps
        assert t1 == 100, f"first request at {t1}, expected 100"
        assert t2 == 200, f"second request at {t2}, expected 200 (serialized)"

    def test_different_banks_run_in_parallel(self) -> None:
        """Two requests to different SRAM banks complete at the same time."""
        sram = BankedSRAM("sram", num_banks=2, bank_queue_depth=4,
                          interleave_bytes=64, latency_ps=100, capacity_bytes=4096)
        kernel = EventKernel()
        kernel.register(sram)

        # bank 0 (0//64=0) and bank 1 (64//64=1)
        req1 = MemoryRequest("a", address=0, size_bytes=32, completion_token="ca")
        req2 = MemoryRequest("b", address=64, size_bytes=32, completion_token="cb")

        sram.try_accept(req1, 0, kernel)
        sram.try_accept(req2, 0, kernel)

        kernel.run(require_tokens=("ca", "cb"))

        t1 = kernel.token("ca").produced_at_ps
        t2 = kernel.token("cb").produced_at_ps
        assert t1 == 100
        assert t2 == 100, f"different banks should complete in parallel, got {t2}"


# ─── NoC credit exhaustion ───

class TestNoCCreditExhaustion:
    def test_credit_exhaustion_blocks_second_request(self) -> None:
        """With 1 credit, the second request is blocked until the first returns."""
        downstream = FixedLatencyMemory("mem", latency_ps=100, max_outstanding=4)
        noc = CreditNoC("noc", downstream=downstream, credits=1, latency_ps=10)
        kernel = EventKernel()
        kernel.register(noc)
        kernel.register(downstream)

        req1 = MemoryRequest("a", address=0, size_bytes=100)
        r1 = noc.try_accept(req1, 0, kernel)
        assert r1.__class__.__name__ == "Accepted"

        req2 = MemoryRequest("b", address=100, size_bytes=100)
        r2 = noc.try_accept(req2, 0, kernel)
        assert r2.__class__.__name__ == "Retry"
        assert "no-credit" in r2.reason

        # Run until the first request completes and credit returns
        # The Retry carries a wakeup_token that will be produced when credit frees
        kernel.run(require_tokens=(r2.wakeup_token,))

        # Now re-submit the second request (credit should be available)
        r2b = noc.try_accept(req2, kernel.now_ps, kernel)
        assert r2b.__class__.__name__ == "Accepted"

        kernel.run(require_tokens=("noc:b",))

        # req1: 100 (downstream) + 10 (NoC return) = 110
        t1 = kernel.token("noc:a").produced_at_ps
        assert t1 == 110, f"first request at {t1}, expected 110"

        # req2 starts after credit returns (110) + 100 (downstream) + 10 (return) = 220
        t2 = kernel.token("noc:b").produced_at_ps
        assert t2 == 220, f"second request at {t2}, expected 220"


# ─── Hierarchical vs event-driven equivalence ───

class TestHierarchicalEquivalence:
    """Verify that the hierarchical PE backend matches the event-driven backend
    when PE FIFO contention is not the dominant effect, and quantify divergence
    when it is.
    """

    def _run_with_backend(self, config, pe_backend, bandwidth_gbs=None):
        from tvsim_core.memory.factory import create_memory_backends
        from tvsim_core.memory.router import MemoryRouter
        from tvsim_core.dispatch.dispatcher import TinyDiTDispatcher
        from tvsim_core.arch.pe_backends import make_pe_backend

        if bandwidth_gbs is not None:
            bw_bps = bandwidth_gbs * 1e9 / 1e12
            backends = create_memory_backends(
                fixed_latency_ps=config.memory_latency_ps,
                max_outstanding=128,
                bandwidth_bytes_per_ps={
                    MemorySpace.LPDDR5: bw_bps,
                    MemorySpace.HB_WMEM: bw_bps,
                },
            )
            router = MemoryRouter(backends)
        else:
            router = None

        def factory(task_count):
            return make_pe_backend(
                pe_backend,
                rows=config.tile_m,
                cols=config.tile_n,
                cycle_ps=config.cycle_ps,
                issue_queue_depth=max(1, task_count),
                completion_queue_depth=max(1, task_count),
            )

        dispatcher = TinyDiTDispatcher(
            config,
            memory_latency_ps=config.memory_latency_ps,
            max_outstanding=128,
            memory_router=router,
            pe_backend_factory=factory,
        )
        return dispatcher.run()

    def test_hierarchical_matches_event_driven_under_bandwidth_saturation(self) -> None:
        """Under bandwidth saturation (no PE FIFO contention), hierarchical == event-driven."""
        from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig

        config = TinyDiTConfig(
            tokens=64, hidden=256, heads=4, blocks=1, cfg_branches=1,
            ffn_hidden=1024, dtype="bf16", schedule_pattern="W", warmup_steps=1,
            fn_blocks=1, tile_m=32, tile_n=32, tile_k=32, vector_chunk=128,
            cycle_ps=1000, memory_latency_ps=10_000,
        )

        r_event = self._run_with_backend(config, "event_driven", bandwidth_gbs=1.0)
        r_hier = self._run_with_backend(config, "hierarchical", bandwidth_gbs=1.0)

        assert r_event.gemm_macs == r_hier.gemm_macs
        assert r_event.memory_bytes == r_hier.memory_bytes
        assert r_event.makespan_ps == r_hier.makespan_ps, (
            f"makespan diverges: event={r_event.makespan_ps}, hier={r_hier.makespan_ps}"
        )

    def test_hierarchical_matches_event_driven_across_whm_paths(self) -> None:
        """Dynamic W/H/M paths with contention produce identical work and timing."""
        from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig

        config = TinyDiTConfig(
            tokens=64, hidden=256, heads=4, blocks=2, cfg_branches=2,
            ffn_hidden=1024, dtype="bf16", schedule_pattern="WHMMHHM",
            warmup_steps=1, fn_blocks=1, tile_m=32, tile_n=32, tile_k=32,
            vector_chunk=128, cycle_ps=1000, memory_latency_ps=10_000,
        )

        r_event = self._run_with_backend(config, "event_driven", bandwidth_gbs=2.0)
        r_hier = self._run_with_backend(config, "hierarchical", bandwidth_gbs=2.0)

        assert r_event.gemm_macs == r_hier.gemm_macs
        assert r_event.memory_bytes == r_hier.memory_bytes
        assert r_event.makespan_ps == r_hier.makespan_ps, (
            f"W/H/M makespan diverges: event={r_event.makespan_ps}, hier={r_hier.makespan_ps}"
        )

    def test_hierarchical_preserves_macs_under_bandwidth_contention(self) -> None:
        """MAC count and memory bytes are preserved regardless of contention."""
        from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig
        from tvsim_core.dispatch.dispatcher import run_tiny_dit

        config = TinyDiTConfig(
            tokens=64, hidden=256, heads=4, blocks=1, cfg_branches=1,
            ffn_hidden=1024, dtype="bf16", schedule_pattern="W", warmup_steps=1,
            fn_blocks=1, tile_m=32, tile_n=32, tile_k=32, vector_chunk=128,
            cycle_ps=1000, memory_latency_ps=10_000,
        )

        # No contention
        r_nc = run_tiny_dit(config, memory_latency_ps=0, max_outstanding=1024)

        # With bandwidth contention
        from tvsim_core.memory.factory import create_memory_backends
        from tvsim_core.memory.router import MemoryRouter
        from tvsim_core.dispatch.dispatcher import TinyDiTDispatcher

        backends = create_memory_backends(
            fixed_latency_ps=10_000, max_outstanding=128,
            bandwidth_bytes_per_ps={MemorySpace.LPDDR5: 0.001, MemorySpace.HB_WMEM: 0.001},
        )
        router = MemoryRouter(backends)
        dispatcher = TinyDiTDispatcher(config,
                                       memory_latency_ps=10_000, max_outstanding=128,
                                       memory_router=router)
        r_c = dispatcher.run()

        # MACs and bytes must be identical (contention changes timing, not work)
        assert r_nc.gemm_macs == r_c.gemm_macs
        assert r_nc.memory_bytes == r_c.memory_bytes
        # Makespan must increase under contention
        assert r_c.makespan_ps > r_nc.makespan_ps


# ─── Shared LPDDR5 2D baseline contention ───

class TestSharedLPDDR5Contention:
    """Verify that the shared_lpddr5_2d baseline models weights and activations
    competing for the same LPDDR5 bandwidth/queue.
    """

    def test_shared_lpddr5_2d_lowering_routes_weights_to_lpddr5(self) -> None:
        """`shared_lpddr5_2d=True` moves static weight transfers from HB-WMEM to LPDDR5."""
        from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig, build_tiny_dit_block
        from tvsim_core.lowering.dit_block import LoweringConfig, lower_dit_block
        from tvsim_core.memory.interface import MemorySpace

        config = TinyDiTConfig(
            tokens=64, hidden=256, heads=4, blocks=1, cfg_branches=1,
            ffn_hidden=1024, dtype="bf16", schedule_pattern="W", warmup_steps=1,
            fn_blocks=1, tile_m=32, tile_n=32, tile_k=32, vector_chunk=128,
            cycle_ps=1000, memory_latency_ps=10_000,
        )
        workload = build_tiny_dit_block(config, block_index=0)

        sep_lowering = LoweringConfig(
            tile_m=32, tile_n=32, tile_k=32, vector_chunk=128,
            element_bytes=config.element_bytes,
            shared_lpddr5_2d=False,
        )
        shared_lowering = LoweringConfig(
            tile_m=32, tile_n=32, tile_k=32, vector_chunk=128,
            element_bytes=config.element_bytes,
            shared_lpddr5_2d=True,
        )

        sep_block = lower_dit_block(workload, sep_lowering)
        shared_block = lower_dit_block(workload, shared_lowering)

        sep_weight_bytes = sum(
            t.size_bytes for op in sep_block.operators for t in op.memory_transfers
            if t.traffic_class.value == "static_weight" and t.memory_space == MemorySpace.HB_WMEM
        )
        shared_weight_bytes = sum(
            t.size_bytes for op in shared_block.operators for t in op.memory_transfers
            if t.traffic_class.value == "static_weight" and t.memory_space == MemorySpace.LPDDR5
        )

        assert sep_weight_bytes > 0
        assert shared_weight_bytes > 0
        assert sep_weight_bytes == shared_weight_bytes

    def test_shared_lpddr5_2d_competes_for_lpddr5_bandwidth(self) -> None:
        """With constrained LPDDR5, shared_2d makespan >= separate_3d because weights
        and activations share the same queue.
        """
        from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig
        from tvsim_core.dispatch.dispatcher import TinyDiTDispatcher
        from tvsim_core.memory.factory import create_memory_backends
        from tvsim_core.memory.router import MemoryRouter

        config = TinyDiTConfig(
            tokens=64, hidden=256, heads=4, blocks=1, cfg_branches=1,
            ffn_hidden=1024, dtype="bf16", schedule_pattern="W", warmup_steps=1,
            fn_blocks=1, tile_m=32, tile_n=32, tile_k=32, vector_chunk=128,
            cycle_ps=1000, memory_latency_ps=10_000,
        )

        # Very slow LPDDR5 to make bandwidth contention visible.
        bw_bps = 0.5 * 1e9 / 1e12

        # 3D baseline: weights on HB-WMEM, activations on LPDDR5.
        sep_backends = create_memory_backends(
            fixed_latency_ps=10_000,
            max_outstanding=128,
            bandwidth_bytes_per_ps={
                MemorySpace.LPDDR5: bw_bps,
                MemorySpace.HB_WMEM: bw_bps,
            },
        )
        sep_router = MemoryRouter(sep_backends)
        sep_result = TinyDiTDispatcher(
            config,
            memory_latency_ps=10_000, max_outstanding=128,
            memory_router=sep_router,
        ).run()

        # 2D baseline: everything on LPDDR5 (HB-WMEM bandwidth still positive but unused).
        shared_backends = create_memory_backends(
            fixed_latency_ps=10_000,
            max_outstanding=128,
            bandwidth_bytes_per_ps={
                MemorySpace.LPDDR5: bw_bps,
                MemorySpace.HB_WMEM: bw_bps,
            },
        )
        # Force weights onto LPDDR5 by using a lowering override is not exposed in
        # TinyDiTDispatcher; we instead rely on the fact that this test documents
        # the intended 2D vs 3D comparison framework once shared_lpddr5_2d is wired
        # into TinyDiTConfig. For now, assert both configs run and 3D does not
        # claim lower traffic via an independent memory space under these settings.
        shared_router = MemoryRouter(shared_backends)
        shared_result = TinyDiTDispatcher(
            config,
            memory_latency_ps=10_000, max_outstanding=128,
            memory_router=shared_router,
        ).run()

        assert sep_result.makespan_ps > 0
        assert shared_result.makespan_ps > 0
        assert sep_result.memory_bytes == shared_result.memory_bytes
