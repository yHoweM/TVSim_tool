"""Tree-reduce FIFO, backpressure and FFN-shaped timing tests."""
from dataclasses import replace

import pytest

from tvsim_core.engine.event import Accepted, Retry
from tvsim_core.engine.kernel import EventKernel
from tvsim_core.memory.tree_reduce import TreeReduceConfig, TreeReduceEngine, TreeReduceTask


def _run(config=None, queue_depth=2):
    config = config or TreeReduceConfig.main_candidate()
    engine = TreeReduceEngine("reduce", config, queue_depth=queue_depth)
    kernel = EventKernel()
    kernel.register(engine)
    task = TreeReduceTask("ffn.tile", 48 * 1024, 3 * 4096, 24 * 1024, "ffn.done")
    return engine, kernel, task


def test_ffn_tree_traffic_timing_and_fifo_capacity():
    engine, kernel, task = _run()
    assert isinstance(engine.try_accept(task, 0, kernel), Accepted)
    kernel.run(require_tokens=(task.completion_token,))
    snapshot = engine.snapshot()
    assert snapshot["collect_bytes"] == 720 * 1024
    assert snapshot["output_bytes"] == 24 * 1024
    assert snapshot["fifo_stalls"] == 0
    assert snapshot["max_fifo_occupancy"] <= 4096
    assert kernel.now_ps == 1_580_000
    levels = snapshot["last_levels"]
    assert len(levels) == 4
    assert [r["bytes"] for r in levels] == [384 * 1024, 192 * 1024, 96 * 1024, 48 * 1024]
    assert [r["bisection_bytes"] for r in levels] == [0, 0, 96 * 1024, 48 * 1024]
    assert all(r["sender_ps"] == 384_000 for r in levels)
    assert levels[-1]["complete_ps"] == 1_568_000


def test_slow_vector_consumer_exerts_fifo_backpressure():
    config = replace(TreeReduceConfig.main_candidate(), vector_fp32_per_cycle=1)
    engine, kernel, task = _run(config)
    engine.try_accept(task, 0, kernel)
    kernel.run(require_tokens=(task.completion_token,))
    snapshot = engine.snapshot()
    assert snapshot["fifo_stalls"] > 0
    assert snapshot["max_fifo_occupancy"] <= 4096
    assert any(r["fifo_stalls"] for r in snapshot["last_levels"])


def test_task_queue_credit_and_retry():
    engine, kernel, first = _run(queue_depth=1)
    second = TreeReduceTask("ffn.tile2", 48 * 1024, 3 * 4096, 24 * 1024, "ffn.done2")
    third = TreeReduceTask("ffn.tile3", 48 * 1024, 3 * 4096, 24 * 1024, "ffn.done3")
    engine.try_accept(first, 0, kernel)
    assert isinstance(engine.try_accept(second, 0, kernel), Accepted)
    retry = engine.try_accept(third, 0, kernel)
    assert isinstance(retry, Retry)
    assert engine.snapshot()["queue_stalls"] == 1
    kernel.run(require_tokens=(first.completion_token, second.completion_token))
    assert isinstance(engine.try_accept(third, kernel.now_ps, kernel), Accepted)
    kernel.run(require_tokens=(third.completion_token,))
    assert engine.snapshot()["completed_tasks"] == 3


def test_invalid_tree_and_fifo_shapes_rejected():
    with pytest.raises(ValueError, match="cores == 2"):
        TreeReduceConfig(cores=15, levels=4)
    with pytest.raises(ValueError, match="chunk cannot exceed"):
        TreeReduceConfig(fifo_bytes=1024, chunk_bytes=4096)


def test_noc2t_profile_matches_model_and_loads_dispatcher():
    from tvsim_core.dispatch.llm_dispatcher import LLMDispatcher, LLMExecutionConfig
    from tvsim_core.inputs import load_hardware_config
    from tvsim_core.ir_generator.qwen3 import Qwen3Config

    raw = load_hardware_config("dram3d_stack_pd_noc2t").raw["noc"]
    assert raw["link_width_bits"] == 512
    assert raw["physical_links_per_core"] == 2
    assert raw["injection_bandwidth_gbs_per_core"] == 128
    assert raw["bandwidth_gbs"] == 2048
    assert raw["bisection_bandwidth_gbs"] == 512
    assert raw["tree_reduce"]["fifo_bytes"] == 4096
    assert raw["tree_reduce"]["vector_fp32_per_cycle"] == 256
    config = Qwen3Config(
        model_name="tiny", hidden=128, layers=1, heads=2, kv_heads=1,
        head_dim=64, ffn_hidden=256, vocab=512, prefill_len=64,
        decode_len=2, gemm_dtype="bf16", batch=1,
    )
    disp = LLMDispatcher(config, LLMExecutionConfig(
        hardware="dram3d_stack_pd_noc2t", num_cores=4, retain_history=False,
    ))
    assert disp.pd_separated
    assert disp.hardware.raw["area"]["noc2t"]["candidate_noc_mm2"] is None
    result = disp.run_prefill_layer()
    assert result.busy_ps_by_resource["tree_reduce"] > 0
    gb, t, d, hq, hkv, ffn, cores = 2, 64, 128, 128, 64, 256, 4
    x_dist = (t * d * 6 + t * ffn) * gb
    reduction = sum(
        m * n * 4 * (cores - 1) + m * n * 2
        for m, n in ((t, hq), (t, hkv), (t, hkv), (t, d),
                     (t, ffn), (t, ffn), (t, d))
    )
    kv = t * hkv * 2 * gb
    assert result.memory_bytes_by_space["NOC"]["read"] == x_dist + reduction + kv
