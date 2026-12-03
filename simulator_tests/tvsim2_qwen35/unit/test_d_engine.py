"""D engine (MAC-tree GEMV resource) and PD routing unit tests."""

from __future__ import annotations

from dataclasses import replace

from tvsim_core.arch.d_engine import DEngine, DEngineTask
from tvsim_core.arch.resource_graph import ResourceGraph, ResourceGraphConfig
from tvsim_core.dispatch.llm_dispatcher import LLMDispatcher, LLMExecutionConfig
from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.inputs import load_hardware_config
from tvsim_core.ir_generator.qwen3 import Qwen3Config


def _kernel_with(engine: DEngine) -> EventKernel:
    kernel = EventKernel()
    kernel.register(engine)
    return kernel


def test_service_time_is_ceil_macs_over_lanes_plus_latency() -> None:
    engine = DEngine(
        "d", mac_lanes=1024, cycle_ps=1000,
        pipeline_latency_cycles=8, queue_depth=4,
    )
    assert engine.service_ps(1024) == (1 + 8) * 1000
    assert engine.service_ps(1025) == (2 + 8) * 1000
    assert engine.service_ps(1) == (1 + 8) * 1000


def test_tasks_overlap_in_pipeline_and_busy_tracks_input_occupancy() -> None:
    engine = DEngine("d0", mac_lanes=1024, cycle_ps=1000,
                     pipeline_latency_cycles=8, queue_depth=8)
    kernel = _kernel_with(engine)
    tokens = []
    for i, macs in enumerate((1024, 2048, 4096)):
        task = DEngineTask(f"t{i}", macs, completion_token=f"t{i}.done")
        assert isinstance(engine.try_accept(task, 0, kernel), Accepted)
        tokens.append(f"t{i}.done")
    kernel.run(require_tokens=tuple(tokens))
    # Input beats start at cycles 0/1/3. Pipeline latency affects completion,
    # not throughput: busy = 1+2+4 and the last result completes at cycle 15.
    assert engine.busy_ps == (1 + 2 + 4) * 1000
    assert kernel.now_ps == 15_000
    assert engine.processed_macs == 1024 + 2048 + 4096
    assert engine.completed_tasks == 3


def test_queue_full_backpressure_retries() -> None:
    engine = DEngine("d1", mac_lanes=1024, cycle_ps=1000,
                     pipeline_latency_cycles=0, queue_depth=1)
    kernel = _kernel_with(engine)
    first = DEngineTask("a", 4096, completion_token="a.done")
    second = DEngineTask("b", 4096, completion_token="b.done")
    assert isinstance(engine.try_accept(first, 0, kernel), Accepted)
    # queue_depth=1: the first task is still queued (dispatch happens via
    # the scheduled event), so the second sees a full queue.
    result = engine.try_accept(second, 0, kernel)
    assert isinstance(result, Retry)
    kernel.run(require_tokens=(result.wakeup_token, "a.done"))
    assert isinstance(engine.try_accept(second, kernel.now_ps, kernel), Accepted)
    kernel.run(require_tokens=("b.done",))
    assert engine.completed_tasks == 2
    assert engine.queue_stalls == 1


def test_resource_graph_builds_d_engines_only_for_pd_profiles() -> None:
    hom = ResourceGraph(
        ResourceGraphConfig.from_hardware_config(
            load_hardware_config("dram3d_stack"), num_cores=2
        )
    )
    assert all(core.d is None for core in hom.cores)

    pd = ResourceGraph(
        ResourceGraphConfig.from_hardware_config(
            load_hardware_config("dram3d_stack_pd"), num_cores=2
        )
    )
    assert all(core.d is not None for core in pd.cores)
    assert pd.cores[0].d.mac_lanes == 1024  # from dram3d_stack_pd.json


def _tiny(batch: int) -> Qwen3Config:
    # prefill_len=64 so tiny prefill M=64xB stays > m_threshold=32 -> P
    # (32 would now route to D after the 2026-10-10 re-freeze 16 -> 32).
    return Qwen3Config(
        model_name="qwen3-tiny", hidden=128, layers=1, heads=2, kv_heads=1,
        head_dim=64, ffn_hidden=256, vocab=512, prefill_len=64, decode_len=4,
        gemm_dtype="bf16", batch=batch,
    )


def test_pd_routing_decode_d_prefill_p() -> None:
    # Decode at B <= m_threshold routes every GEMM to D; prefill to P.
    disp = LLMDispatcher(
        _tiny(batch=1),
        LLMExecutionConfig(hardware="dram3d_stack_pd", num_cores=4,
                           retain_history=False),
    )
    assert disp.pd_separated and disp.m_threshold == 32
    decode = disp.run_decode_step(step=1)
    assert decode.gemm_macs_by_engine.get("D", 0) == decode.gemm_macs
    assert decode.gemm_macs_by_engine.get("P", 0) == 0
    assert set(decode.engine_by_op.values()) == {"D"}
    assert decode.executed_d_engine_tasks > 0

    prefill = disp.run_prefill_layer()
    assert prefill.gemm_macs_by_engine.get("P", 0) == prefill.gemm_macs
    assert set(prefill.engine_by_op.values()) == {"P"}
    assert prefill.executed_d_engine_tasks == 0
    # D busy is reported on PD runs and zero for prefill.
    assert prefill.busy_ps_by_resource.get("d_engine") == 0
    assert decode.busy_ps_by_resource["d_engine"] > 0


def test_pd_routing_respects_m_threshold_boundary() -> None:
    # B=64 decode weight GEMMs have M=64 > m_threshold=32 -> P; attention
    # (per-sequence M=1) stays on D. (Boundary moved 16 -> 32 on 2026-10-10.)
    disp = LLMDispatcher(
        _tiny(batch=64),
        LLMExecutionConfig(hardware="dram3d_stack_pd", num_cores=4,
                           retain_history=False),
    )
    decode = disp.run_decode_step(step=1)
    assert "P" in decode.gemm_macs_by_engine and "D" in decode.gemm_macs_by_engine
    roles = {op: e for op, e in decode.engine_by_op.items()}
    for op, engine in roles.items():
        short = op.split(".")[1]  # l{L}.{op}[.s{seq}]
        if short in ("qk", "pv"):
            assert engine == "D", op
        else:
            assert engine == "P", op


def test_homogeneous_dispatch_has_no_engine_fields() -> None:
    disp = LLMDispatcher(
        _tiny(batch=1),
        LLMExecutionConfig(hardware="dram3d_stack", num_cores=4,
                           retain_history=False),
    )
    assert not disp.pd_separated
    decode = disp.run_decode_step(step=1)
    assert decode.gemm_macs_by_engine == {}
    assert decode.engine_by_op == {}
    assert "d_engine" not in decode.busy_ps_by_resource
