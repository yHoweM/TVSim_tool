"""Traceable tiny DiT workload used by the end-to-end integration path."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR


DTYPE_BYTES = {"int8": 1, "fp16": 2, "bf16": 2, "fp32": 4}


@dataclass(frozen=True)
class TinyDiTConfig:
    tokens: int
    hidden: int
    heads: int
    blocks: int
    cfg_branches: int
    ffn_hidden: int
    dtype: str
    schedule_pattern: str
    warmup_steps: int
    fn_blocks: int
    tile_m: int
    tile_n: int
    tile_k: int
    vector_chunk: int
    cycle_ps: int
    memory_latency_ps: int

    def __post_init__(self) -> None:
        integer_fields = (
            self.tokens,
            self.hidden,
            self.heads,
            self.blocks,
            self.cfg_branches,
            self.ffn_hidden,
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.vector_chunk,
            self.cycle_ps,
        )
        if min(integer_fields) <= 0 or self.memory_latency_ps < 0:
            raise ValueError("tiny DiT dimensions and timing parameters are invalid")
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"unsupported dtype: {self.dtype}")
        if len(self.schedule_pattern) < self.warmup_steps:
            raise ValueError("schedule is shorter than the warmup window")
        if set(self.schedule_pattern) - set("WHM"):
            raise ValueError("schedule_pattern may contain only W/H/M")
        if self.schedule_pattern[: self.warmup_steps] != "W" * self.warmup_steps:
            raise ValueError("warmup steps must be represented by W")
        if "W" in self.schedule_pattern[self.warmup_steps :]:
            raise ValueError("W may not appear after the warmup window")
        if not 0 < self.fn_blocks <= self.blocks:
            raise ValueError("fn_blocks must be in [1, blocks]")

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def element_bytes(self) -> int:
        return DTYPE_BYTES[self.dtype]


def _required(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    try:
        return mapping[key]
    except KeyError as error:
        raise ValueError(f"tiny DiT fixture missing {section}.{key}") from error


def _is_unified_workload(data: Mapping[str, Any]) -> bool:
    """Detect unified ``tvsim_core/inputs/AIworkload_config`` schema."""
    return any(key in data for key in ("schema_version", "profile_name", "precision", "op_templates"))


def config_from_dict(data: Mapping[str, Any]) -> TinyDiTConfig:
    if _is_unified_workload(data):
        from tvsim_core.inputs import AIWorkloadConfig

        return AIWorkloadConfig.from_dict(data).to_tiny_dit_config()

    model = _required(data, "model", "root")
    cachedit = _required(data, "cachedit", "root")
    hardware = _required(data, "hardware", "root")
    return TinyDiTConfig(
        tokens=int(_required(model, "tokens", "model")),
        hidden=int(_required(model, "hidden", "model")),
        heads=int(_required(model, "heads", "model")),
        blocks=int(_required(model, "blocks", "model")),
        cfg_branches=int(_required(model, "cfg_branches", "model")),
        ffn_hidden=int(_required(model, "ffn_hidden", "model")),
        dtype=str(_required(model, "dtype", "model")),
        schedule_pattern=str(_required(cachedit, "schedule_pattern", "cachedit")),
        warmup_steps=int(_required(cachedit, "warmup_steps", "cachedit")),
        fn_blocks=int(_required(cachedit, "fn_blocks", "cachedit")),
        tile_m=int(_required(hardware, "tile_m", "hardware")),
        tile_n=int(_required(hardware, "tile_n", "hardware")),
        tile_k=int(_required(hardware, "tile_k", "hardware")),
        vector_chunk=int(_required(hardware, "vector_chunk", "hardware")),
        cycle_ps=int(_required(hardware, "cycle_ps", "hardware")),
        memory_latency_ps=int(_required(hardware, "memory_latency_ps", "hardware")),
    )


def load_tiny_dit(path: str | Path) -> TinyDiTConfig:
    from tvsim_core.inputs import _WORKLOAD_DIR

    raw_path = Path(path)
    if not raw_path.exists() and "/" not in str(path) and "\\" not in str(path):
        candidate = _WORKLOAD_DIR / (str(path) if str(path).endswith(".json") else f"{path}.json")
        if candidate.exists():
            raw_path = candidate

    with raw_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("tiny DiT fixture root must be an object")
    return config_from_dict(data)


def build_tiny_dit_block(config: TinyDiTConfig, block_index: int = 0) -> WorkloadIR:
    """Build one resource-independent pre-norm DiT block.

    Q, K and V intentionally share only the layer-norm dependency.  This keeps
    their fan-out visible to the runtime instead of imposing a false chain.
    """

    if not 0 <= block_index < config.blocks:
        raise ValueError("block_index is outside the configured model")
    prefix = f"block{block_index}"
    t, h, f = config.tokens, config.hidden, config.ffn_hidden
    score_shape = (config.heads, t, t)
    shapes = {
        "x": (t, h),
        "norm1": (t, h),
        "q": (t, h),
        "k": (t, h),
        "v": (t, h),
        "scores": score_shape,
        "probs": score_shape,
        "context": (t, h),
        "attn_out": (t, h),
        "resid1": (t, h),
        "norm2": (t, h),
        "ffn_up": (t, f),
        "ffn_act": (t, f),
        "ffn_down": (t, h),
        "output": (t, h),
    }
    producer = {
        "norm1": "norm1",
        "q": "q_proj",
        "k": "k_proj",
        "v": "v_proj",
        "scores": "qk",
        "probs": "softmax",
        "context": "pv",
        "attn_out": "out_proj",
        "resid1": "residual1",
        "norm2": "norm2",
        "ffn_up": "ffn_up",
        "ffn_act": "gelu",
        "ffn_down": "ffn_down",
        "output": "residual2",
    }
    consumers = {
        "x": ("norm1", "residual1"),
        "norm1": ("q_proj", "k_proj", "v_proj"),
        "q": ("qk",),
        "k": ("qk",),
        "v": ("pv",),
        "scores": ("softmax",),
        "probs": ("pv",),
        "context": ("out_proj",),
        "attn_out": ("residual1",),
        "resid1": ("norm2", "residual2"),
        "norm2": ("ffn_up",),
        "ffn_up": ("gelu",),
        "ffn_act": ("ffn_down",),
        "ffn_down": ("residual2",),
    }
    tensors = tuple(
        TensorIR(
            f"{prefix}.{name}",
            shape,
            config.dtype,
            producer=None if name == "x" else f"{prefix}.{producer[name]}",
            consumers=tuple(f"{prefix}.{item}" for item in consumers.get(name, ())),
        )
        for name, shape in shapes.items()
    )

    def tensor(name: str) -> str:
        return f"{prefix}.{name}"

    def op(name: str) -> str:
        return f"{prefix}.{name}"

    gemm = {"m": t, "k": h, "n": h}
    ops = (
        OpIR(op("norm1"), "vector", (tensor("x"),), (tensor("norm1"),),
             attrs={"operation": "layer_norm", "elements": t * h, "input_count": 1}),
        OpIR(op("q_proj"), "gemm", (tensor("norm1"),), (tensor("q"),),
             data_deps=(op("norm1"),), attrs=gemm),
        OpIR(op("k_proj"), "gemm", (tensor("norm1"),), (tensor("k"),),
             data_deps=(op("norm1"),), attrs=gemm),
        OpIR(op("v_proj"), "gemm", (tensor("norm1"),), (tensor("v"),),
             data_deps=(op("norm1"),), attrs=gemm),
        OpIR(op("qk"), "gemm", (tensor("q"), tensor("k")), (tensor("scores"),),
             data_deps=(op("q_proj"), op("k_proj")),
             attrs={"m": t, "n": t, "k": config.head_dim, "batch": config.heads,
                    "attention_role": "qk"}),
        OpIR(op("softmax"), "softmax", (tensor("scores"),), (tensor("probs"),),
             data_deps=(op("qk"),),
             attrs={"rows": config.heads * t, "columns": t, "input_count": 1,
                    "attention_role": "softmax"}),
        OpIR(op("pv"), "gemm", (tensor("probs"), tensor("v")), (tensor("context"),),
             data_deps=(op("softmax"), op("v_proj")),
             attrs={"m": t, "n": config.head_dim, "k": t, "batch": config.heads,
                    "attention_role": "pv"}),
        OpIR(op("out_proj"), "gemm", (tensor("context"),), (tensor("attn_out"),),
             data_deps=(op("pv"),), attrs=gemm),
        OpIR(op("residual1"), "vector", (tensor("x"), tensor("attn_out")),
             (tensor("resid1"),), data_deps=(op("out_proj"),),
             attrs={"operation": "vadd", "elements": t * h, "input_count": 2}),
        OpIR(op("norm2"), "vector", (tensor("resid1"),), (tensor("norm2"),),
             data_deps=(op("residual1"),),
             attrs={"operation": "layer_norm", "elements": t * h, "input_count": 1}),
        OpIR(op("ffn_up"), "gemm", (tensor("norm2"),), (tensor("ffn_up"),),
             data_deps=(op("norm2"),), attrs={"m": t, "n": f, "k": h}),
        OpIR(op("gelu"), "vector", (tensor("ffn_up"),), (tensor("ffn_act"),),
             data_deps=(op("ffn_up"),),
             attrs={"operation": "gelu", "elements": t * f, "input_count": 1}),
        OpIR(op("ffn_down"), "gemm", (tensor("ffn_act"),), (tensor("ffn_down"),),
             data_deps=(op("gelu"),), attrs={"m": t, "n": h, "k": f}),
        OpIR(op("residual2"), "vector", (tensor("resid1"), tensor("ffn_down")),
             (tensor("output"),), data_deps=(op("residual1"), op("ffn_down")),
             attrs={"operation": "vadd", "elements": t * h, "input_count": 2}),
    )
    return WorkloadIR(
        "1.0",
        tensors,
        ops,
        metadata={
            "workload": "tiny_dit_block",
            "block_index": block_index,
            "tokens": t,
            "hidden": h,
            "heads": config.heads,
            "dtype": config.dtype,
        },
    )
