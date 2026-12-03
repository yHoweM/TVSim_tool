"""Resource-independent Qwen3 LLM serving workload IR (prefill + decode).

The acceptance oracle for this generator is
``model_validation/evidence/qwen3_workload_baseline.json`` produced by the
standalone formula script ``compute_qwen3_workload_baseline.py``. Every MAC
and byte total derived from the IR built here must match that oracle exactly
(see ``model_validation/runners/run_llm_ir_baseline_check.py``).

Logical-traffic conventions (identical to the oracle, carried per-op as
``io_bytes`` / ``macs`` attrs so the traffic contract is explicit):
- FP8 = 1 B (weights, GEMM in/out, attention scores/probs, KV cache);
  BF16 = 2 B (norm/residual/rope/silu/embed boundary tensors, logits).
- Causal attention MACs use T(T+1)/2 pairs per head; logical score tensors
  keep their full (heads, T, context) shape.
- QK^T / PV logical read volumes use GQA-expanded views (n_q heads);
  the physical KV-cache footprint (n_kv heads) is carried separately as
  ``kv_physical_read_bytes`` for the DRAM-traffic contract.
- Embedding is a row gather: only the looked-up rows count as traffic; the
  full embedding matrix counts toward weight *footprint* (capacity), not
  per-step traffic. lm_head is a dense GEMM: its full matrix is read once
  per request/step.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from tvsim_core.ir_generator.ir import OpIR, TensorIR, WorkloadIR


DTYPE_BYTES = {"fp8": 1, "fp16": 2, "bf16": 2, "fp32": 4}


@dataclass(frozen=True)
class Qwen3Config:
    model_name: str
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn_hidden: int
    vocab: int
    prefill_len: int
    decode_len: int
    tie_word_embeddings: bool = False
    # Qwen3 applies RMSNorm to q/k per head before RoPE; the Llama family
    # does not.  True reproduces the pre-flag IR bitwise (Qwen3 default).
    qk_norm: bool = True
    gemm_dtype: str = "fp8"
    norm_dtype: str = "bf16"
    # Serving batch size (sequences per request).  B=1 preserves the exact
    # pre-batch IR (op/tensor ids, attrs, metadata); B>1 stacks the batch
    # dimension into the weight-GEMM M axis and generates B independent
    # per-sequence attention pipelines (see _layer_ops).
    batch: int = 1

    def __post_init__(self) -> None:
        dims = (
            self.hidden,
            self.layers,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.ffn_hidden,
            self.vocab,
            self.prefill_len,
            self.decode_len,
        )
        if not self.model_name or min(dims) <= 0:
            raise ValueError("Qwen3 model name and dimensions must be positive")
        if self.batch <= 0:
            raise ValueError("batch must be positive")
        if self.heads % self.kv_heads:
            raise ValueError("heads must be a multiple of kv_heads (GQA)")
        for dtype in (self.gemm_dtype, self.norm_dtype):
            if dtype not in DTYPE_BYTES:
                raise ValueError(f"unsupported dtype: {dtype}")

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim


def _required(mapping: Mapping[str, Any], key: str, section: str) -> Any:
    try:
        return mapping[key]
    except KeyError as error:
        raise ValueError(f"Qwen3 profile missing {section}.{key}") from error


def config_from_dict(data: Mapping[str, Any]) -> Qwen3Config:
    model = _required(data, "model", "root")
    serving = data.get("serving", {})
    precision = data.get("precision", {})
    return Qwen3Config(
        model_name=str(_required(model, "name", "model")),
        hidden=int(_required(model, "hidden_size", "model")),
        layers=int(_required(model, "num_hidden_layers", "model")),
        heads=int(_required(model, "num_attention_heads", "model")),
        kv_heads=int(_required(model, "num_key_value_heads", "model")),
        head_dim=int(_required(model, "head_dim", "model")),
        ffn_hidden=int(_required(model, "intermediate_size", "model")),
        vocab=int(_required(model, "vocab_size", "model")),
        prefill_len=int(serving.get("prefill_len", 2048)),
        decode_len=int(serving.get("decode_len", 512)),
        tie_word_embeddings=bool(model.get("tie_word_embeddings", False)),
        qk_norm=bool(model.get("qk_norm", True)),
        gemm_dtype=str(precision.get("gemm_compute", "fp8")),
        norm_dtype=str(precision.get("norm_residual", "bf16")),
        batch=int(serving.get("batch", 1)),
    )


def load_qwen3(path: str | Path) -> Qwen3Config:
    from tvsim_core.inputs import _WORKLOAD_DIR

    raw_path = Path(path)
    if not raw_path.exists() and "/" not in str(path) and "\\" not in str(path):
        candidate = _WORKLOAD_DIR / (str(path) if str(path).endswith(".json") else f"{path}.json")
        if candidate.exists():
            raw_path = candidate
    with raw_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Qwen3 profile root must be an object")
    return config_from_dict(data)


def _layer_ops(
    config: Qwen3Config,
    prefix: str,
    tokens: int,
    context: int,
) -> tuple[list[TensorIR], list[OpIR]]:
    """One decoder layer. tokens = per-sequence width, context = per-sequence
    attention span (equal-length batch assumption).

    Batch semantics (user-confirmed 2026-09-24): the weight GEMMs stack the
    batch into their M axis (m = tokens * batch, weights read once — the core
    batching benefit); attention runs as ``batch`` INDEPENDENT per-sequence
    pipelines (never one (B·T)×(B·T) attention), each carried as its own
    qk/softmax/pv op triple with a ``sequence_index`` attr, and the KV cache
    is written per sequence from per-sequence K/V tensors.  With batch = 1
    the generated IR is bit-identical to the pre-batch generator (ids,
    ordering, attrs).
    """
    t, c = tokens, context
    b = config.batch
    d, hq, hkv, i = config.hidden, config.q_dim, config.kv_dim, config.ffn_hidden
    heads, hd = config.heads, config.head_dim
    g, nb = config.gemm_dtype, config.norm_dtype
    gb, nbb = DTYPE_BYTES[g], DTYPE_BYTES[nb]
    tb = t * b  # stacked batch axis for weight GEMMs / element-wise ops

    def sfx(seq: int) -> str:
        return f".s{seq}" if b > 1 else ""

    def tn(name: str) -> str:
        return f"{prefix}.{name}"

    def on(name: str) -> str:
        return f"{prefix}.{name}"

    seq_names = {
        base: [f"{base}{sfx(s)}" for s in range(b)]
        for base in ("q", "k", "v", "q_rope", "k_rope", "scores", "probs", "ctx")
    }
    shapes: dict[str, tuple[tuple[int, ...], str]] = {
        "x": ((tb, d), nb),
        "ln1": ((tb, d), nb),
        "attn_out": ((tb, d), g),
        "res1": ((tb, d), nb),
        "ln2": ((tb, d), nb),
        "gate": ((tb, i), g),
        "up": ((tb, i), g),
        "act": ((tb, i), nb),
        "ffn_out": ((tb, d), g),
        "out": ((tb, d), nb),
    }
    for base, per_dim in (("q", hq), ("k", hkv), ("v", hkv),
                          ("q_rope", hq), ("k_rope", hkv), ("ctx", hq)):
        for name in seq_names[base]:
            shapes[name] = ((t, per_dim), g)
    for base in ("scores", "probs"):
        for name in seq_names[base]:
            shapes[name] = ((heads, t, c), g)

    producers: dict[str, str] = {
        "ln1": "ln1",
        "attn_out": "o_proj",
        "res1": "res1",
        "ln2": "ln2",
        "gate": "ffn_gate",
        "up": "ffn_up",
        "act": "silu_mul",
        "ffn_out": "ffn_down",
        "out": "res2",
    }
    for base, producer in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"),
                           ("q_rope", "rope"), ("k_rope", "rope"),
                           ("scores", None), ("probs", None), ("ctx", None)):
        for s, name in enumerate(seq_names[base]):
            if base == "scores":
                producers[name] = f"qk{sfx(s)}"
            elif base == "probs":
                producers[name] = f"softmax{sfx(s)}"
            elif base == "ctx":
                producers[name] = f"pv{sfx(s)}"
            else:
                producers[name] = producer

    consumers: dict[str, tuple[str, ...]] = {
        "x": ("ln1", "res1"),
        "ln1": ("q_proj", "k_proj", "v_proj"),
        "attn_out": ("res1",),
        "res1": ("ln2", "res2"),
        "ln2": ("ffn_gate", "ffn_up"),
        "gate": ("silu_mul",),
        "up": ("silu_mul",),
        "act": ("ffn_down",),
        "ffn_out": ("res2",),
    }
    for s in range(b):
        if config.qk_norm:
            consumers[seq_names["q"][s]] = ("qk_norm",)
            consumers[seq_names["k"][s]] = ("qk_norm", f"kv_append{sfx(s)}")
        else:
            # Llama family: no QK-norm; q/k feed RoPE directly.
            consumers[seq_names["q"][s]] = ("rope",)
            consumers[seq_names["k"][s]] = ("rope", f"kv_append{sfx(s)}")
        consumers[seq_names["v"][s]] = (f"kv_append{sfx(s)}", f"pv{sfx(s)}")
        consumers[seq_names["q_rope"][s]] = (f"qk{sfx(s)}",)
        consumers[seq_names["k_rope"][s]] = (f"qk{sfx(s)}",)
        consumers[seq_names["scores"][s]] = (f"softmax{sfx(s)}",)
        consumers[seq_names["probs"][s]] = (f"pv{sfx(s)}",)
        consumers[seq_names["ctx"][s]] = ("o_proj",)

    ordered_names = ["x", "ln1"]
    for base in ("q", "k", "v", "q_rope", "k_rope", "scores", "probs", "ctx"):
        ordered_names.extend(seq_names[base])
    ordered_names.extend(
        ["attn_out", "res1", "ln2", "gate", "up", "act", "ffn_out", "out"]
    )
    tensors = [
        TensorIR(
            tn(name),
            shapes[name][0],
            shapes[name][1],
            producer=None if name == "x" else on(producers[name]),
            consumers=tuple(on(csm) for csm in consumers.get(name, ())),
        )
        for name in ordered_names
    ]

    causal = t == c
    causal_pairs = t * (t + 1) // 2
    qk_macs = heads * causal_pairs * hd if causal else heads * t * c * hd

    def gemm(name, inputs, outputs, deps, attrs):
        return OpIR(on(name), "gemm", tuple(tn(x) for x in inputs),
                    tuple(tn(x) for x in outputs),
                    data_deps=tuple(on(x) for x in deps), attrs=attrs)

    def vector(name, inputs, outputs, deps, attrs):
        return OpIR(on(name), "vector", tuple(tn(x) for x in inputs),
                    tuple(tn(x) for x in outputs),
                    data_deps=tuple(on(x) for x in deps), attrs=attrs)

    def proj_attrs(n: int, k: int) -> dict[str, Any]:
        return {"m": tb, "n": n, "k": k, "static_weight": True,
                "compute_dtype": g, "bytes_category": "gemm_io",
                "io_bytes": tb * (k + n) * gb}

    ops = [
        vector("ln1", ("x",), ("ln1",), (),
               {"operation": "rmsnorm", "elements": tb * d,
                "bytes_category": "layer_norms",
                "io_bytes": 2 * tb * d * nbb}),
        gemm("q_proj", ("ln1",), seq_names["q"], ("ln1",), proj_attrs(hq, d)),
        gemm("k_proj", ("ln1",), seq_names["k"], ("ln1",), proj_attrs(hkv, d)),
        gemm("v_proj", ("ln1",), seq_names["v"], ("ln1",), proj_attrs(hkv, d)),
    ]
    if config.qk_norm:
        # QK-norm: RMSNorm over head_dim per head, applied to q and k.
        ops.append(
            vector("qk_norm", (*seq_names["q"], *seq_names["k"]), (),
                   ("q_proj", "k_proj"),
                   {"operation": "rmsnorm", "elements": tb * (hq + hkv),
                    "bytes_category": "qk_norm",
                    "io_bytes": 2 * tb * (hq + hkv) * nbb})
        )
    ops.append(
        vector("rope", (*seq_names["q"], *seq_names["k"]),
               (*seq_names["q_rope"], *seq_names["k_rope"]),
               ("qk_norm",) if config.qk_norm else ("q_proj", "k_proj"),
               {"operation": "rope", "elements": tb * (hq + hkv),
                "bytes_category": "rope",
                "io_bytes": 2 * tb * (hq + hkv) * nbb}),
    )
    for s in range(b):
        # Per-sequence attention pipeline: independent causal attention over
        # its own context, never a (B*T) x (B*T) joint attention.
        seq_attr = {"sequence_index": s} if b > 1 else {}
        ops.append(OpIR(on(f"kv_append{sfx(s)}"), "memory",
                        (tn(seq_names["k"][s]), tn(seq_names["v"][s])), (),
                        data_deps=(on("k_proj"), on("v_proj")),
                        attrs={"operation": "kv_append",
                               "bytes": t * hkv * 2 * gb,
                               "bytes_category": "kv_write", **seq_attr}))
        ops.append(gemm(f"qk{sfx(s)}",
                        (seq_names["q_rope"][s], seq_names["k_rope"][s]),
                        (seq_names["scores"][s],), ("rope",),
                        {"m": t, "n": c, "k": hd, "batch": heads,
                         "static_weight": False,
                         "attention_role": "qk", "compute_dtype": g,
                         "causal": causal,
                         "macs": qk_macs,
                         "io_bytes": (t * hq + c * hq + heads * t * c) * gb,
                         "kv_physical_read_bytes": (0 if causal else c * hkv * gb),
                         "bytes_category": "attention_internal", **seq_attr}))
        ops.append(OpIR(on(f"softmax{sfx(s)}"), "softmax",
                        (tn(seq_names["scores"][s]),),
                        (tn(seq_names["probs"][s]),),
                        data_deps=(on(f"qk{sfx(s)}"),),
                        attrs={"rows": heads * t, "columns": c, "input_count": 1,
                               "attention_role": "softmax",
                               "bytes_category": "attention_internal",
                               "io_bytes": 2 * heads * t * c * gb, **seq_attr}))
        ops.append(gemm(f"pv{sfx(s)}",
                        (seq_names["probs"][s], seq_names["v"][s]),
                        (seq_names["ctx"][s],), (f"softmax{sfx(s)}", "v_proj"),
                        {"m": t, "n": hd, "k": c, "batch": heads,
                         "static_weight": False,
                         "attention_role": "pv", "compute_dtype": g,
                         "causal": causal,
                         "macs": qk_macs,
                         "io_bytes": (heads * t * c + c * hq + t * hq) * gb,
                         "kv_physical_read_bytes": (0 if causal else c * hkv * gb),
                         "bytes_category": "attention_internal", **seq_attr}))
    ops.extend([
        gemm("o_proj", seq_names["ctx"], ("attn_out",),
             tuple(f"pv{sfx(s)}" for s in range(b)), proj_attrs(d, hq)),
        vector("res1", ("x", "attn_out"), ("res1",), ("o_proj",),
               {"operation": "vadd", "elements": tb * d,
                "bytes_category": "residuals",
                "io_bytes": 3 * tb * d * nbb}),
        vector("ln2", ("res1",), ("ln2",), ("res1",),
               {"operation": "rmsnorm", "elements": tb * d,
                "bytes_category": "layer_norms",
                "io_bytes": 2 * tb * d * nbb}),
        gemm("ffn_gate", ("ln2",), ("gate",), ("ln2",), proj_attrs(i, d)),
        gemm("ffn_up", ("ln2",), ("up",), ("ln2",), proj_attrs(i, d)),
        vector("silu_mul", ("gate", "up"), ("act",), ("ffn_gate", "ffn_up"),
               {"operation": "silu_mul", "elements": tb * i,
                "bytes_category": "silu_mul",
                "io_bytes": 3 * tb * i * nbb}),
        gemm("ffn_down", ("act",), ("ffn_out",), ("silu_mul",),
             proj_attrs(d, i)),
        vector("res2", ("res1", "ffn_out"), ("out",), ("res1", "ffn_down"),
               {"operation": "vadd", "elements": tb * d,
                "bytes_category": "residuals",
                "io_bytes": 3 * tb * d * nbb}),
    ])
    return tensors, ops


def _assemble(
    config: Qwen3Config,
    tokens: int,
    decode_step: int | None,
) -> WorkloadIR:
    """embed -> L decoder layers -> final norm -> lm_head."""
    t = tokens
    b = config.batch
    context = t if decode_step is None else config.prefill_len + decode_step
    d, v = config.hidden, config.vocab
    g, nb = config.gemm_dtype, config.norm_dtype

    embed_out = "step_embed" if decode_step is not None else "tok_embed"
    tensors: list[TensorIR] = [
        TensorIR(embed_out, (t * b, d), nb, producer="embed")
    ]
    ops: list[OpIR] = [
        OpIR("embed", "embed", (), (embed_out,),
             attrs={"operation": "embed_rows", "elements": t * b * d,
                    "bytes_category": "embed_rows",
                    "io_bytes": t * b * d * DTYPE_BYTES[nb]})
    ]
    prev_op = "embed"
    for layer in range(config.layers):
        lt, lo = _layer_ops(config, f"l{layer}", t, context)
        for tensor in lt:
            if tensor.tensor_id.endswith(".x"):
                tensor = TensorIR(
                    tensor.tensor_id, tensor.shape, tensor.dtype,
                    producer=prev_op, consumers=tensor.consumers,
                )
            tensors.append(tensor)
        ops.extend(lo)
        prev_op = f"l{layer}.res2"
    prev_out = f"l{config.layers - 1}.out"
    tensors.append(TensorIR("final_norm_out", (t * b, d), nb, producer="final_norm"))
    tensors.append(TensorIR("logits", (b, v), nb, producer="lm_head"))
    ops.append(OpIR("final_norm", "vector", (prev_out,), ("final_norm_out",),
                    data_deps=(prev_op,),
                    attrs={"operation": "rmsnorm", "elements": t * b * d,
                           "bytes_category": "final_norm",
                           "io_bytes": 2 * t * b * d * DTYPE_BYTES[nb]}))
    # lm_head: last token per sequence (batch rows); the untied matrix is
    # read once per request/step, a tied matrix is the shared embedding
    # table (no extra weight traffic).
    ops.append(OpIR("lm_head", "gemm", ("final_norm_out",), ("logits",),
                    data_deps=("final_norm",),
                    attrs={"m": b, "n": v, "k": d,
                           "static_weight": not config.tie_word_embeddings,
                           "compute_dtype": g, "last_token_only": True,
                           "bytes_category": "lm_head_io",
                           "io_bytes": b * (d * DTYPE_BYTES[g] + v * DTYPE_BYTES[nb])}))
    metadata = {
        "workload": (
            "qwen3_prefill" if decode_step is None else "qwen3_decode_step"
        ),
        "model_name": config.model_name,
        "tokens": t,
        "context": context,
        "decode_step": decode_step,
        "precision_contract": {
            "gemm": g,
            "norm_residual": nb,
            "kv_cache": g,
        },
    }
    if b > 1:
        # B=1 metadata stays bit-identical to the pre-batch generator
        # (the IR digest covers metadata).
        metadata["batch"] = b
    return WorkloadIR("1.0", tuple(tensors), tuple(ops), metadata=metadata)


def build_qwen3_prefill(config: Qwen3Config) -> WorkloadIR:
    return _assemble(config, config.prefill_len, None)


def build_qwen3_decode_step(config: Qwen3Config, step: int) -> WorkloadIR:
    if not 1 <= step <= config.decode_len:
        raise ValueError("decode step outside configured range")
    return _assemble(config, 1, step)


@dataclass(frozen=True)
class Qwen3IRStats:
    macs: int
    weight_traffic_bytes: int
    kv_write_bytes: int
    kv_physical_read_bytes: int
    activation_bytes: Mapping[str, int]

    @property
    def total_bytes(self) -> int:
        return (
            self.weight_traffic_bytes
            + self.kv_write_bytes
            + sum(self.activation_bytes.values())
        )


def calculate_ir_stats(workload: WorkloadIR) -> Qwen3IRStats:
    """Derive MAC/byte totals from the IR graph (per-op explicit contracts)."""
    g = workload.metadata["precision_contract"]["gemm"]
    macs = 0
    weight_bytes = 0
    kv_write = 0
    kv_read = 0
    activation: dict[str, int] = {}

    for op in workload.ops:
        category = str(op.attrs.get("bytes_category", "misc"))
        if op.kind == "memory":
            if op.attrs.get("operation") == "kv_append":
                kv_write += int(op.attrs["bytes"])
            continue
        if "io_bytes" not in op.attrs:
            raise ValueError(f"{op.op_id} is missing its io_bytes contract")
        activation[category] = activation.get(category, 0) + int(op.attrs["io_bytes"])
        if op.kind == "gemm":
            if "macs" in op.attrs:
                macs += int(op.attrs["macs"])
            else:
                macs += (
                    int(op.attrs.get("batch", 1))
                    * int(op.attrs["m"])
                    * int(op.attrs["n"])
                    * int(op.attrs["k"])
                )
            if op.attrs.get("static_weight"):
                weight_bytes += int(op.attrs["k"]) * int(op.attrs["n"]) * DTYPE_BYTES[g]
            kv_read += int(op.attrs.get("kv_physical_read_bytes", 0))
    return Qwen3IRStats(macs, weight_bytes, kv_write, kv_read, activation)
