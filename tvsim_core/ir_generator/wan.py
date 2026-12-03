"""Resource-independent Wan2.1 single-transformer-block workload."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
from typing import Any, Mapping

from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR


DTYPE_BYTES = {"bf16": 2}
COMPUTE_DTYPES = frozenset({"int8", "bf16"})


@dataclass(frozen=True)
class WanConfig:
    model_name: str
    visual_tokens: int
    hidden: int
    heads: int
    head_dim: int
    ffn_hidden: int
    blocks: int
    text_len: int
    text_dim: int
    cfg_branches: int
    dtype: str
    gemm_compute_dtype: str = "int8"
    weight_storage_dtype: str = "bf16"
    activation_dtype: str = "int8"
    kv_cache_dtype: str = "int8"
    attention_backend: str = "sageattn2pp"
    attention_qk_dtype: str = "int8"
    attention_pv_dtype: str = "int8"

    def __post_init__(self) -> None:
        dimensions = (
            self.visual_tokens,
            self.hidden,
            self.heads,
            self.head_dim,
            self.ffn_hidden,
            self.blocks,
            self.text_len,
            self.text_dim,
            self.cfg_branches,
        )
        if not self.model_name or min(dimensions) <= 0:
            raise ValueError("Wan model name and dimensions must be positive")
        if self.hidden != self.heads * self.head_dim:
            raise ValueError("hidden must equal heads * head_dim")
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"unsupported Wan dtype: {self.dtype}")
        if self.gemm_compute_dtype not in COMPUTE_DTYPES:
            raise ValueError(f"unsupported GEMM compute dtype: {self.gemm_compute_dtype}")
        if self.weight_storage_dtype not in DTYPE_BYTES:
            raise ValueError(f"unsupported weight storage dtype: {self.weight_storage_dtype}")
        if self.activation_dtype not in {"int8", "bf16"}:
            raise ValueError(f"unsupported activation dtype: {self.activation_dtype}")
        if self.kv_cache_dtype not in {"int8", "bf16"}:
            raise ValueError(f"unsupported KV-cache dtype: {self.kv_cache_dtype}")
        if self.attention_backend not in {"materialized", "sageattn2pp"}:
            raise ValueError(f"unsupported attention backend: {self.attention_backend}")
        if self.attention_qk_dtype not in COMPUTE_DTYPES:
            raise ValueError(f"unsupported attention QK dtype: {self.attention_qk_dtype}")
        if self.attention_pv_dtype not in COMPUTE_DTYPES:
            raise ValueError(f"unsupported attention PV dtype: {self.attention_pv_dtype}")

    @property
    def element_bytes(self) -> int:
        return DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class WanBlockStats:
    op_macs: Mapping[str, int]
    op_logical_bytes: Mapping[str, int]

    @property
    def total_macs(self) -> int:
        return sum(self.op_macs.values())

    @property
    def total_logical_bytes(self) -> int:
        return sum(self.op_logical_bytes.values())


def _required(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    try:
        return mapping[key]
    except KeyError as error:
        raise ValueError(f"Wan profile missing {section}.{key}") from error


def _is_unified_workload(data: Mapping[str, Any]) -> bool:
    """Detect unified ``tvsim_core/inputs/AIworkload_config`` schema."""
    return any(key in data for key in ("schema_version", "profile_name", "precision", "op_templates"))


def config_from_dict(data: Mapping[str, Any]) -> WanConfig:
    if _is_unified_workload(data):
        from tvsim_core.inputs import AIWorkloadConfig

        return AIWorkloadConfig.from_dict(data).to_wan_config()

    model = _required(data, "model", "root")
    return WanConfig(
        model_name=str(_required(model, "name", "model")),
        visual_tokens=int(_required(model, "visual_tokens", "model")),
        hidden=int(_required(model, "hidden", "model")),
        heads=int(_required(model, "heads", "model")),
        head_dim=int(_required(model, "head_dim", "model")),
        ffn_hidden=int(_required(model, "ffn_hidden", "model")),
        blocks=int(_required(model, "blocks", "model")),
        text_len=int(_required(model, "text_len", "model")),
        text_dim=int(_required(model, "text_dim", "model")),
        cfg_branches=int(_required(model, "cfg_branches", "model")),
        dtype=str(_required(model, "dtype", "model")).lower(),
    )


def load_wan(path: str | Path) -> WanConfig:
    from tvsim_core.inputs import _WORKLOAD_DIR

    raw_path = Path(path)
    if not raw_path.exists() and "/" not in str(path) and "\\" not in str(path):
        candidate = _WORKLOAD_DIR / (str(path) if str(path).endswith(".json") else f"{path}.json")
        if candidate.exists():
            raw_path = candidate

    with raw_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Wan profile root must be an object")
    return config_from_dict(data)


def build_wan_block(config: WanConfig, block_index: int = 0) -> WorkloadIR:
    """Build one pre-norm Wan block without resource or cycle assumptions.

    Gates are represented as expanded logical views so vector traffic counts
    one gate operand per output element. Q/K/V projections share their norm
    dependency and are therefore true fan-out nodes.
    """

    if not 0 <= block_index < config.blocks:
        raise ValueError("block_index is outside the configured Wan model")

    prefix = f"block{block_index}"
    t, h = config.visual_tokens, config.hidden
    l, d, f = config.text_len, config.text_dim, config.ffn_hidden
    score_self = (config.heads, t, t)
    score_cross = (config.heads, t, l)
    shapes = {
        "x": (t, h),
        "text": (l, d),
        "self_gate": (t, h),
        "ffn_gate": (t, h),
        "self_norm": (t, h),
        "self_q": (t, h),
        "self_k": (t, h),
        "self_v": (t, h),
        "self_scores": score_self,
        "self_probs": score_self,
        "self_context": (t, h),
        "self_out": (t, h),
        "self_gated": (t, h),
        "after_self": (t, h),
        "cross_norm": (t, h),
        "cross_q": (t, h),
        "cross_k": (l, h),
        "cross_v": (l, h),
        "cross_scores": score_cross,
        "cross_probs": score_cross,
        "cross_context": (t, h),
        "cross_out": (t, h),
        "after_cross": (t, h),
        "ffn_norm": (t, h),
        "ffn_up": (t, f),
        "ffn_act": (t, f),
        "ffn_down": (t, h),
        "ffn_gated": (t, h),
        "output": (t, h),
    }
    producers = {
        "self_norm": "self_norm",
        "self_q": "self_q_proj",
        "self_k": "self_k_proj",
        "self_v": "self_v_proj",
        "self_scores": "self_qk",
        "self_probs": "self_softmax",
        "self_context": "self_pv",
        "self_out": "self_out_proj",
        "self_gated": "self_gate_mul",
        "after_self": "self_residual",
        "cross_norm": "cross_norm",
        "cross_q": "cross_q_proj",
        "cross_k": "cross_k_proj",
        "cross_v": "cross_v_proj",
        "cross_scores": "cross_qk",
        "cross_probs": "cross_softmax",
        "cross_context": "cross_pv",
        "cross_out": "cross_out_proj",
        "after_cross": "cross_residual",
        "ffn_norm": "ffn_norm",
        "ffn_up": "ffn_up",
        "ffn_act": "gelu",
        "ffn_down": "ffn_down",
        "ffn_gated": "ffn_gate_mul",
        "output": "ffn_residual",
    }
    consumers = {
        "x": ("self_norm", "self_residual"),
        "text": ("cross_k_proj", "cross_v_proj"),
        "self_gate": ("self_gate_mul",),
        "ffn_gate": ("ffn_gate_mul",),
        "self_norm": ("self_q_proj", "self_k_proj", "self_v_proj"),
        "self_q": ("self_qk",),
        "self_k": ("self_qk",),
        "self_v": ("self_pv",),
        "self_scores": ("self_softmax",),
        "self_probs": ("self_pv",),
        "self_context": ("self_out_proj",),
        "self_out": ("self_gate_mul",),
        "self_gated": ("self_residual",),
        "after_self": ("cross_norm", "cross_residual"),
        "cross_norm": ("cross_q_proj",),
        "cross_q": ("cross_qk",),
        "cross_k": ("cross_qk",),
        "cross_v": ("cross_pv",),
        "cross_scores": ("cross_softmax",),
        "cross_probs": ("cross_pv",),
        "cross_context": ("cross_out_proj",),
        "cross_out": ("cross_residual",),
        "after_cross": ("ffn_norm", "ffn_residual"),
        "ffn_norm": ("ffn_up",),
        "ffn_up": ("gelu",),
        "ffn_act": ("ffn_down",),
        "ffn_down": ("ffn_gate_mul",),
        "ffn_gated": ("ffn_residual",),
    }

    def tensor(name: str) -> str:
        return f"{prefix}.{name}"

    def op(name: str) -> str:
        return f"{prefix}.{name}"

    external = {"x", "text", "self_gate", "ffn_gate"}
    tensors = tuple(
        TensorIR(
            tensor(name),
            shape,
            config.dtype,
            producer=None if name in external else op(producers[name]),
            consumers=tuple(op(consumer) for consumer in consumers.get(name, ())),
        )
        for name, shape in shapes.items()
    )
    static_h = {
        "m": t,
        "n": h,
        "k": h,
        "static_weight": True,
        "compute_dtype": config.gemm_compute_dtype,
    }
    ops = (
        OpIR(op("self_norm"), "vector", (tensor("x"),), (tensor("self_norm"),),
             attrs={"operation": "layer_norm", "elements": t * h, "input_count": 1}),
        OpIR(op("self_q_proj"), "gemm", (tensor("self_norm"),), (tensor("self_q"),),
             data_deps=(op("self_norm"),), attrs=static_h),
        OpIR(op("self_k_proj"), "gemm", (tensor("self_norm"),), (tensor("self_k"),),
             data_deps=(op("self_norm"),), attrs=static_h),
        OpIR(op("self_v_proj"), "gemm", (tensor("self_norm"),), (tensor("self_v"),),
             data_deps=(op("self_norm"),), attrs=static_h),
        OpIR(op("self_qk"), "gemm", (tensor("self_q"), tensor("self_k")),
             (tensor("self_scores"),), data_deps=(op("self_q_proj"), op("self_k_proj")),
             attrs={"m": t, "n": t, "k": config.head_dim,
                    "batch": config.heads, "static_weight": False,
                    "attention_role": "qk", "compute_dtype": config.attention_qk_dtype}),
        OpIR(op("self_softmax"), "softmax", (tensor("self_scores"),),
             (tensor("self_probs"),), data_deps=(op("self_qk"),),
             attrs={"rows": config.heads * t, "columns": t, "input_count": 1,
                    "attention_role": "softmax"}),
        OpIR(op("self_pv"), "gemm", (tensor("self_probs"), tensor("self_v")),
             (tensor("self_context"),), data_deps=(op("self_softmax"), op("self_v_proj")),
             attrs={"m": t, "n": config.head_dim, "k": t,
                    "batch": config.heads, "static_weight": False,
                    "attention_role": "pv", "compute_dtype": config.attention_pv_dtype}),
        OpIR(op("self_out_proj"), "gemm", (tensor("self_context"),),
             (tensor("self_out"),), data_deps=(op("self_pv"),), attrs=static_h),
        OpIR(op("self_gate_mul"), "vector", (tensor("self_out"), tensor("self_gate")),
             (tensor("self_gated"),), data_deps=(op("self_out_proj"),),
             attrs={"operation": "vmul", "elements": t * h, "input_count": 2}),
        OpIR(op("self_residual"), "vector", (tensor("x"), tensor("self_gated")),
             (tensor("after_self"),), data_deps=(op("self_gate_mul"),),
             attrs={"operation": "vadd", "elements": t * h, "input_count": 2}),
        OpIR(op("cross_norm"), "vector", (tensor("after_self"),),
             (tensor("cross_norm"),), data_deps=(op("self_residual"),),
             attrs={"operation": "layer_norm", "elements": t * h, "input_count": 1}),
        OpIR(op("cross_q_proj"), "gemm", (tensor("cross_norm"),), (tensor("cross_q"),),
             data_deps=(op("cross_norm"),), attrs=static_h),
        OpIR(op("cross_k_proj"), "gemm", (tensor("text"),), (tensor("cross_k"),),
             attrs={"m": l, "n": h, "k": d, "static_weight": True,
                    "compute_dtype": config.gemm_compute_dtype}),
        OpIR(op("cross_v_proj"), "gemm", (tensor("text"),), (tensor("cross_v"),),
             attrs={"m": l, "n": h, "k": d, "static_weight": True,
                    "compute_dtype": config.gemm_compute_dtype}),
        OpIR(op("cross_qk"), "gemm", (tensor("cross_q"), tensor("cross_k")),
             (tensor("cross_scores"),),
             data_deps=(op("cross_q_proj"), op("cross_k_proj")),
             attrs={"m": t, "n": l, "k": config.head_dim,
                    "batch": config.heads, "static_weight": False,
                    "attention_role": "qk", "compute_dtype": config.attention_qk_dtype}),
        OpIR(op("cross_softmax"), "softmax", (tensor("cross_scores"),),
             (tensor("cross_probs"),), data_deps=(op("cross_qk"),),
             attrs={"rows": config.heads * t, "columns": l, "input_count": 1,
                    "attention_role": "softmax"}),
        OpIR(op("cross_pv"), "gemm", (tensor("cross_probs"), tensor("cross_v")),
             (tensor("cross_context"),),
             data_deps=(op("cross_softmax"), op("cross_v_proj")),
             attrs={"m": t, "n": config.head_dim, "k": l,
                    "batch": config.heads, "static_weight": False,
                    "attention_role": "pv", "compute_dtype": config.attention_pv_dtype}),
        OpIR(op("cross_out_proj"), "gemm", (tensor("cross_context"),),
             (tensor("cross_out"),), data_deps=(op("cross_pv"),), attrs=static_h),
        OpIR(op("cross_residual"), "vector", (tensor("after_self"), tensor("cross_out")),
             (tensor("after_cross"),),
             data_deps=(op("self_residual"), op("cross_out_proj")),
             attrs={"operation": "vadd", "elements": t * h, "input_count": 2}),
        OpIR(op("ffn_norm"), "vector", (tensor("after_cross"),), (tensor("ffn_norm"),),
             data_deps=(op("cross_residual"),),
             attrs={"operation": "layer_norm", "elements": t * h, "input_count": 1}),
        OpIR(op("ffn_up"), "gemm", (tensor("ffn_norm"),), (tensor("ffn_up"),),
             data_deps=(op("ffn_norm"),),
             attrs={"m": t, "n": f, "k": h, "static_weight": True,
                    "compute_dtype": config.gemm_compute_dtype}),
        OpIR(op("gelu"), "vector", (tensor("ffn_up"),), (tensor("ffn_act"),),
             data_deps=(op("ffn_up"),),
             attrs={"operation": "gelu", "elements": t * f, "input_count": 1}),
        OpIR(op("ffn_down"), "gemm", (tensor("ffn_act"),), (tensor("ffn_down"),),
             data_deps=(op("gelu"),),
             attrs={"m": t, "n": h, "k": f, "static_weight": True,
                    "compute_dtype": config.gemm_compute_dtype}),
        OpIR(op("ffn_gate_mul"), "vector", (tensor("ffn_down"), tensor("ffn_gate")),
             (tensor("ffn_gated"),), data_deps=(op("ffn_down"),),
             attrs={"operation": "vmul", "elements": t * h, "input_count": 2}),
        OpIR(op("ffn_residual"), "vector", (tensor("after_cross"), tensor("ffn_gated")),
             (tensor("output"),),
             data_deps=(op("cross_residual"), op("ffn_gate_mul")),
             attrs={"operation": "vadd", "elements": t * h, "input_count": 2}),
    )
    return WorkloadIR(
        "1.0",
        tensors,
        ops,
        metadata={
            "workload": "wan21_single_block",
            "model_name": config.model_name,
            "block_index": block_index,
            "visual_tokens": t,
            "hidden": h,
            "heads": config.heads,
            "head_dim": config.head_dim,
            "ffn_hidden": f,
            "text_len": l,
            "text_dim": d,
            "blocks": config.blocks,
            "cfg_branches": config.cfg_branches,
            "dtype": config.dtype,
            "precision_contract": {
                "gemm_compute": config.gemm_compute_dtype,
                "weight_storage": config.weight_storage_dtype,
                "activation": config.activation_dtype,
                "kv_cache": config.kv_cache_dtype,
                "norm_residual": config.dtype,
                "attention_backend": config.attention_backend,
                "attention_qk": config.attention_qk_dtype,
                "attention_pv": config.attention_pv_dtype,
            },
        },
    )


def calculate_block_stats(workload: WorkloadIR) -> WanBlockStats:
    """Calculate MACs and logical operand traffic directly from the IR.

    GEMM traffic counts A, B (including static weights), and C once. Vector
    traffic counts all input and output tensor elements once. This is a
    logical-volume contract, not a cache/DRAM traffic prediction.
    """

    tensors = {tensor.tensor_id: tensor for tensor in workload.tensors}
    dtype = str(workload.metadata["dtype"])
    element_bytes = DTYPE_BYTES[dtype]
    op_macs: dict[str, int] = {}
    op_bytes: dict[str, int] = {}
    for operation in workload.ops:
        short_name = operation.op_id.split(".", 1)[-1]
        if operation.kind == "gemm":
            m, n, k = (int(operation.attrs[key]) for key in ("m", "n", "k"))
            batch = int(operation.attrs.get("batch", 1))
            op_macs[short_name] = batch * m * n * k
            activation_elements = sum(prod(tensors[name].shape) for name in operation.inputs)
            output_elements = sum(prod(tensors[name].shape) for name in operation.outputs)
            weight_elements = k * n if bool(operation.attrs["static_weight"]) else 0
            op_bytes[short_name] = (
                activation_elements + weight_elements + output_elements
            ) * element_bytes
        else:
            op_macs[short_name] = 0
            op_bytes[short_name] = sum(
                prod(tensors[name].shape)
                for name in (*operation.inputs, *operation.outputs)
            ) * element_bytes
    return WanBlockStats(op_macs, op_bytes)


def block_contract(config: WanConfig, block_index: int = 0) -> dict[str, Any]:
    workload = build_wan_block(config, block_index)
    stats = calculate_block_stats(workload)
    return {
        "model_name": config.model_name,
        "shape": {
            "visual_tokens": config.visual_tokens,
            "hidden": config.hidden,
            "heads": config.heads,
            "head_dim": config.head_dim,
            "ffn_hidden": config.ffn_hidden,
            "blocks": config.blocks,
            "text_len": config.text_len,
            "text_dim": config.text_dim,
            "cfg_branches": config.cfg_branches,
            "dtype": config.dtype,
        },
        "single_block": {
            "macs_by_op": dict(stats.op_macs),
            "logical_bytes_by_op": dict(stats.op_logical_bytes),
            "total_macs": stats.total_macs,
            "total_logical_bytes": stats.total_logical_bytes,
            "ir_digest": workload.digest(),
        },
    }

