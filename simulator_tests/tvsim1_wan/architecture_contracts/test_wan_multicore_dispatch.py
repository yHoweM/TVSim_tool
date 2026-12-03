"""WanDispatcher and ResourceGraph integration acceptance tests.

Validates that the 8-core ResourceGraph + RoundRobinScheduler can be
attached to the production WanDispatcher path and produces a complete
W/H/M run with correct per-core accounting, MAC totals, and state
sequence.  Exercises the auto-scheduler injection added for the JSA
integration milestone.
"""

from __future__ import annotations

import pytest

from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.dispatch.scheduler import RoundRobinScheduler
from tvsim_core.ir_generator.wan import WanConfig


def _whm_config() -> WanConfig:
    return WanConfig(
        model_name="wan_multicore_test",
        visual_tokens=64,
        hidden=64,
        heads=1,
        head_dim=64,
        ffn_hidden=128,
        blocks=1,
        text_len=16,
        text_dim=64,
        cfg_branches=1,
        dtype="bf16",
    )


def _execution() -> WanExecutionConfig:
    return WanExecutionConfig(
        pe_backend="event_driven",
        tile_m=64,
        tile_n=64,
        tile_k=64,
        vector_chunk=64,
        cycle_ps=1_000,
        memory_latency_ps=1_000,
        max_outstanding=128,
        schedule_pattern="WHM",
        warmup_steps=1,
        fn_blocks=1,
    )


def _rg(num_cores: int = 2) -> ResourceGraph:
    return ResourceGraph(
        ResourceGraphConfig(
            num_cores=num_cores,
            pe_rows=64,
            pe_cols=64,
            dtype="bf16",
        )
    )


class TestWanResourceGraphIntegration:
    def test_auto_scheduler_injected(self) -> None:
        rg = _rg(num_cores=4)
        d = WanDispatcher(_whm_config(), _execution(), resource_graph=rg, trace_enabled=False)
        assert d.scheduler is not None
        assert d.scheduler.num_cores == 4

    def test_explicit_scheduler_preserved(self) -> None:
        rg = _rg(num_cores=2)
        sched = RoundRobinScheduler(2)
        d = WanDispatcher(_whm_config(), _execution(), resource_graph=rg, scheduler=sched, trace_enabled=False)
        assert d.scheduler is sched

    def test_whm_completes_with_per_core_accounting(self) -> None:
        rg = _rg(num_cores=2)
        d = WanDispatcher(_whm_config(), _execution(), resource_graph=rg, trace_enabled=False)
        r = d.run()
        assert r.makespan_ps > 0
        assert r.gemm_macs > 0
        assert r.executed_blocks_by_state == {"W": 1, "H": 1, "M": 1}
        assert "pe_core0" in r.busy_ps_by_resource
        assert "pe_core1" in r.busy_ps_by_resource
        assert r.busy_ps_by_resource["pe_core0"] > 0
        assert r.busy_ps_by_resource["pe_core1"] > 0

    def test_macs_match_single_core(self) -> None:
        cfg = _whm_config()
        exe = _execution()
        r_single = WanDispatcher(cfg, exe, trace_enabled=False).run()
        r_multi = WanDispatcher(cfg, exe, resource_graph=_rg(2), trace_enabled=False).run()
        assert r_multi.gemm_macs == r_single.gemm_macs
        assert r_multi.memory_bytes == r_single.memory_bytes

    def test_run_wan_factory_accepts_resource_graph(self) -> None:
        from tvsim_core.dispatch.dispatcher import run_wan

        rg = _rg(num_cores=2)
        r = run_wan(_whm_config(), _execution(), resource_graph=rg, trace_enabled=False)
        assert r.makespan_ps > 0
        assert r.executed_blocks_by_state == {"W": 1, "H": 1, "M": 1}
