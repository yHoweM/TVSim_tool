"""Comprehensive IR validation, serialization, and shape-contract tests.

Covers:
- WorkloadIR round-trip serialization (to_dict/from_dict) and digest stability
- schema_version compatibility enforcement
- Invalid DAG: missing tensor, duplicate IDs, self-dependency, cycle
- validate_dit_block shape contracts (now reachable after dead-code fix)
- CacheState StaleTransactionError (optimistic concurrency)
- PendingJudge double-resolve guard
"""

from __future__ import annotations

import json
import pytest

from tvsim_core.ir_generator.ir import TensorIR, OpIR, WorkloadIR
from tvsim_core.lowering.dit_block import validate_dit_block
from tvsim_core.dispatch.cache_state import CacheState, StaleTransactionError
from tvsim_core.dispatch.cache_dit import CacheDiTRuntime, CacheDiTConfig
from tvsim_core.dispatch.decision import ReplayDecisionProvider


# ─── Helpers ───

def _make_simple_ir() -> WorkloadIR:
    tensors = (
        TensorIR("a", (4, 8), "bf16", producer=None),
        TensorIR("b", (8, 16), "bf16", producer=None),
        TensorIR("c", (4, 16), "bf16", producer="gemm"),
    )
    ops = (
        OpIR("gemm", "gemm", ("a", "b"), ("c",), attrs={"m": 4, "n": 16, "k": 8}),
    )
    return WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})


def _make_tiny_dit_ir() -> WorkloadIR:
    from tvsim_core.ir_generator.tiny_dit import TinyDiTConfig, build_tiny_dit_block
    config = TinyDiTConfig(
        tokens=64, hidden=128, heads=4, blocks=1, cfg_branches=1,
        ffn_hidden=256, dtype="bf16", schedule_pattern="WHM",
        warmup_steps=1, fn_blocks=1, tile_m=32, tile_n=32, tile_k=32,
        vector_chunk=128, cycle_ps=1000, memory_latency_ps=1000,
    )
    return build_tiny_dit_block(config, 0)


# ─── Serialization ───

class TestRoundTrip:
    def test_simple_ir_round_trip_preserves_digest(self) -> None:
        original = _make_simple_ir()
        restored = WorkloadIR.from_dict(json.loads(json.dumps(original.to_dict())))
        assert original.digest() == restored.digest()

    def test_tiny_dit_round_trip_preserves_digest(self) -> None:
        original = _make_tiny_dit_ir()
        restored = WorkloadIR.from_dict(json.loads(json.dumps(original.to_dict())))
        assert original.digest() == restored.digest()

    def test_round_trip_preserves_all_fields(self) -> None:
        original = _make_tiny_dit_ir()
        restored = WorkloadIR.from_dict(json.loads(json.dumps(original.to_dict())))
        assert original.schema_version == restored.schema_version
        assert len(original.tensors) == len(restored.tensors)
        assert len(original.ops) == len(restored.ops)
        for orig_t, rest_t in zip(original.tensors, restored.tensors):
            assert orig_t.tensor_id == rest_t.tensor_id
            assert orig_t.shape == rest_t.shape
            assert orig_t.dtype == rest_t.dtype
            assert orig_t.producer == rest_t.producer
            assert orig_t.consumers == rest_t.consumers
        for orig_o, rest_o in zip(original.ops, restored.ops):
            assert orig_o.op_id == rest_o.op_id
            assert orig_o.kind == rest_o.kind
            assert orig_o.inputs == rest_o.inputs
            assert orig_o.outputs == rest_o.outputs
            assert orig_o.deps == rest_o.deps
            assert dict(orig_o.attrs) == dict(rest_o.attrs)

    def test_digest_is_deterministic(self) -> None:
        ir1 = _make_simple_ir()
        ir2 = _make_simple_ir()
        assert ir1.digest() == ir2.digest()


# ─── Schema version ───

class TestSchemaVersion:
    def test_unsupported_version_rejected(self) -> None:
        tensors = (TensorIR("a", (1, 1), "bf16", producer=None),)
        ops = (OpIR("nop", "vector", ("a",), ("a",), attrs={"elements": 1, "operation": "identity", "input_count": 1}),)
        with pytest.raises(ValueError, match="unsupported schema_version"):
            WorkloadIR("2.0", tensors, ops, metadata={"dtype": "bf16"})

    def test_empty_version_rejected(self) -> None:
        tensors = (TensorIR("a", (1, 1), "bf16", producer=None),)
        ops = (OpIR("nop", "vector", ("a",), ("a",), attrs={"elements": 1, "operation": "identity", "input_count": 1}),)
        with pytest.raises(ValueError, match="unsupported schema_version"):
            WorkloadIR("", tensors, ops, metadata={"dtype": "bf16"})


# ─── Invalid DAG ───

class TestInvalidDAG:
    def test_missing_tensor_reference_rejected(self) -> None:
        tensors = (TensorIR("a", (1, 1), "bf16", producer=None),)
        ops = (OpIR("gemm", "gemm", ("a", "missing"), ("c",), attrs={}),)
        with pytest.raises(ValueError, match="references missing tensors"):
            WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})

    def test_duplicate_tensor_ids_rejected(self) -> None:
        tensors = (
            TensorIR("a", (1, 1), "bf16", producer=None),
            TensorIR("a", (2, 2), "bf16", producer=None),
        )
        ops = (OpIR("nop", "vector", ("a",), ("a",), attrs={"elements": 1, "operation": "identity", "input_count": 1}),)
        with pytest.raises(ValueError, match="duplicate tensor identifiers"):
            WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})

    def test_duplicate_op_ids_rejected(self) -> None:
        tensors = (
            TensorIR("a", (1, 1), "bf16", producer=None),
            TensorIR("b", (1, 1), "bf16", producer=None),
        )
        ops = (
            OpIR("op", "vector", ("a",), ("b",), attrs={"elements": 1, "operation": "copy", "input_count": 1}),
            OpIR("op", "vector", ("b",), ("a",), attrs={"elements": 1, "operation": "copy", "input_count": 1}),
        )
        with pytest.raises(ValueError, match="duplicate operation identifiers"):
            WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})

    def test_self_dependency_rejected(self) -> None:
        tensors = (TensorIR("a", (1, 1), "bf16", producer=None),)
        ops = (
            OpIR("op", "vector", ("a",), ("a",), data_deps=("op",),
                 attrs={"elements": 1, "operation": "identity", "input_count": 1}),
        )
        with pytest.raises(ValueError, match="depends on itself"):
            WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})

    def test_cycle_rejected(self) -> None:
        tensors = (
            TensorIR("a", (1, 1), "bf16", producer=None),
            TensorIR("b", (1, 1), "bf16", producer=None),
        )
        ops = (
            OpIR("op1", "vector", ("a",), ("b",), data_deps=("op2",),
                 attrs={"elements": 1, "operation": "copy", "input_count": 1}),
            OpIR("op2", "vector", ("b",), ("a",), data_deps=("op1",),
                 attrs={"elements": 1, "operation": "copy", "input_count": 1}),
        )
        with pytest.raises(ValueError, match="cycle"):
            WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})


# ─── Shape contracts (validate_dit_block) ───

class TestShapeContracts:
    def test_valid_tiny_dit_passes_validation(self) -> None:
        workload = _make_tiny_dit_ir()
        elem = validate_dit_block(workload)
        assert elem == 2  # bf16

    def test_gemm_output_shape_mismatch_rejected(self) -> None:
        tensors = (
            TensorIR("a", (4, 8), "bf16", producer=None),
            TensorIR("b", (8, 16), "bf16", producer=None),
            TensorIR("c", (4, 15), "bf16", producer="gemm"),  # wrong: should be (4,16)
        )
        ops = (
            OpIR("gemm", "gemm", ("a", "b"), ("c",),
                 attrs={"m": 4, "n": 16, "k": 8, "static_weight": False}),
        )
        workload = WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})
        with pytest.raises(ValueError, match="inconsistent GEMM output shape"):
            validate_dit_block(workload)

    def test_gemm_single_input_shape_mismatch_rejected(self) -> None:
        tensors = (
            TensorIR("x", (4, 10), "bf16", producer=None),  # wrong: should be (4, 8)
            TensorIR("w", (8, 16), "bf16", producer=None),
            TensorIR("y", (4, 16), "bf16", producer="proj"),
        )
        ops = (
            OpIR("proj", "gemm", ("x",), ("y",),
                 attrs={"m": 4, "n": 16, "k": 8, "static_weight": True}),
        )
        workload = WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})
        with pytest.raises(ValueError, match="inconsistent activation shape"):
            validate_dit_block(workload)

    def test_vector_output_shape_mismatch_rejected(self) -> None:
        tensors = (
            TensorIR("x", (4, 8), "bf16", producer=None),
            TensorIR("y", (4, 9), "bf16", producer="norm"),  # wrong: should be (4, 8)
        )
        ops = (
            OpIR("norm", "vector", ("x",), ("y",),
                 attrs={"operation": "layer_norm", "elements": 32, "input_count": 1}),
        )
        workload = WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})
        with pytest.raises(ValueError, match="inconsistent vector output shape"):
            validate_dit_block(workload)

    def test_unsupported_op_kind_rejected(self) -> None:
        tensors = (
            TensorIR("x", (4, 8), "bf16", producer=None),
            TensorIR("y", (4, 8), "bf16", producer="weird"),
        )
        ops = (
            OpIR("weird", "conv2d", ("x",), ("y",), attrs={}),
        )
        workload = WorkloadIR("1.0", tensors, ops, metadata={"dtype": "bf16"})
        with pytest.raises(ValueError, match="unsupported DiT operator kind"):
            validate_dit_block(workload)


# ─── Cache versioning edge cases ───

class TestCacheStateEdgeCases:
    def test_stale_transaction_error_on_concurrent_commit(self) -> None:
        """A transaction opened before a concurrent commit must fail."""
        from tvsim_core.dispatch.cache_state import CacheTensorRef
        state = CacheState()
        ref0 = CacheTensorRef("Fn", 0x1000, 128, "bf16")
        ref1 = CacheTensorRef("Mn", 0x2000, 128, "bf16")
        ref2 = CacheTensorRef("RMn", 0x3000, 128, "bf16")

        # First commit on branch 0
        tx1 = state.begin(0)
        tx1.stage_all(Fn=ref0, Mn=ref1, RMn=ref2)
        tx1.commit()

        # Open a transaction (snapshots base versions)
        tx2 = state.begin(0)

        # Concurrent commit bumps versions
        tx3 = state.begin(0)
        tx3.stage_all(Fn=ref0, Mn=ref1, RMn=ref2)
        tx3.commit()

        # tx2 must now fail with StaleTransactionError
        tx2.stage_all(Fn=ref0, Mn=ref1, RMn=ref2)
        with pytest.raises(StaleTransactionError, match="changed before commit"):
            tx2.commit()

    def test_pending_judge_double_resolve_rejected(self) -> None:
        """PendingJudge.resolve can only be called once."""
        decisions = {(0, 0): "miss", (1, 0): "hit"}
        runtime = CacheDiTRuntime(
            CacheDiTConfig(warmup_steps=1, fn_blocks=1, total_blocks=1),
            ReplayDecisionProvider(decisions),
        )
        from tvsim_core.dispatch.cache_state import CacheTensorRef
        ref = CacheTensorRef("Fn", 0x1000, 128, "bf16")
        runtime.execute_warmup(0, 0, {"Fn": ref, "Mn": ref, "RMn": ref})

        judge = runtime.begin_judge(1, 0)
        judge.resolve(0.5, None)  # first resolve OK
        with pytest.raises(RuntimeError, match="already been resolved"):
            judge.resolve(0.9, None)  # second must fail
