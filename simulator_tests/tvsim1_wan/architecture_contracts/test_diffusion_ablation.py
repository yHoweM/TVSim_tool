"""Diffusion-machinery ablation contracts (static-graph and naive-cache modes).

These tests pin the semantics of the two reviewer-driven ablations:

* ``static_full_compute`` — a static-graph evaluation that executes every
  (step, branch) as full compute with no Cache-DiT state traffic.  It must
  produce identical MAC counts to the W/H/M replay's full-compute steps and
  zero cache traffic.
* ``naive_global_cache`` — one cache state shared across CFG branches.  The
  naive model must report the same timing/traffic counters as the
  branch-local model (the error is silent) while the dispatcher counts the
  cross-branch stale reads that branch-local versioning prevents.
"""

from __future__ import annotations

from typing import Any

import pytest

from tvsim_core.dispatch.dispatcher import WanDispatcher, WanExecutionConfig
from tvsim_core.ir_generator.wan import WanConfig


def _tiny_wan_config(cfg_branches: int = 2) -> WanConfig:
    return WanConfig(
        model_name="Wan-tiny-ablation-test",
        visual_tokens=8,
        hidden=32,
        heads=4,
        head_dim=8,
        ffn_hidden=64,
        blocks=2,
        text_len=4,
        text_dim=16,
        cfg_branches=cfg_branches,
        dtype="bf16",
    )


def _tiny_execution(**kwargs: Any) -> WanExecutionConfig:
    defaults: dict[str, Any] = dict(
        tile_m=4,
        tile_n=4,
        tile_k=4,
        vector_chunk=8,
        cycle_ps=1_000,
        memory_latency_ps=1_000,
        max_outstanding=128,
        schedule_pattern="WHHM",
        warmup_steps=1,
        fn_blocks=1,
    )
    defaults.update(kwargs)
    return WanExecutionConfig(**defaults)


def _run(execution: WanExecutionConfig) -> Any:
    return WanDispatcher(
        _tiny_wan_config(), execution, trace_enabled=False
    ).run()


def test_static_full_compute_matches_validation_contract() -> None:
    with pytest.raises(ValueError, match="static_full_compute"):
        _tiny_execution(static_full_compute=True)  # schedule is not all-W
    with pytest.raises(ValueError, match="mutually exclusive"):
        _tiny_execution(
            schedule_pattern="WWWW",
            warmup_steps=4,
            static_full_compute=True,
            naive_global_cache=True,
        )


def test_static_full_compute_removes_cache_traffic() -> None:
    static = _run(
        _tiny_execution(
            schedule_pattern="WWWW",
            warmup_steps=4,
            static_full_compute=True,
        )
    )
    # 4 steps x 2 CFG branches x 2 blocks, all full compute.
    assert static.executed_blocks_by_state == {"W": 16, "H": 0, "M": 0}
    assert static.cache_executions == ()
    assert static.cache_memory_bytes == 0

    replay = _run(_tiny_execution())
    # Static evaluation executes every step as full compute; the W/H/M replay
    # executes 2 W + 2 M full passes and 2 H prefix passes per branch.
    assert replay.executed_blocks_by_state == {"W": 4, "H": 4, "M": 4}
    assert static.gemm_macs > replay.gemm_macs
    assert replay.cache_memory_bytes > 0


def test_naive_global_cache_is_a_silent_error() -> None:
    branch_local = _run(_tiny_execution())
    naive = _run(_tiny_execution(naive_global_cache=True))

    # WHHM schedule, 2 branches: after warmup the last committer is branch 1,
    # so every branch-0 HIT reads foreign state; branch-1 HITs stay fresh.
    # H steps = 2 -> stale hits = 2 (branch 0 only), 3 tensor loads each.
    assert naive.naive_stale_hit_executions == 2
    assert naive.naive_stale_tensor_loads == 6
    assert branch_local.naive_stale_hit_executions == 0

    # The naive model's timing, traffic, and compute counters are identical
    # to the branch-local model: the error is silent in the reported metrics.
    assert naive.makespan_ps == branch_local.makespan_ps
    assert naive.memory_bytes == branch_local.memory_bytes
    assert naive.gemm_macs == branch_local.gemm_macs
    assert naive.memory_bytes_by_space == branch_local.memory_bytes_by_space
