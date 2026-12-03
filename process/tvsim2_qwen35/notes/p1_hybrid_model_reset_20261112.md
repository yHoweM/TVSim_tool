# P1 — Hybrid-model reset for the 16 GiB edge 3D-DRAM design

Date: 2026-11-12

> Superseded for active model selection by
> `p2_edge_hybrid_npu_positioning_20261112.md`. The active main/auxiliary pair
> is Qwen3.5-9B + MiniCPM-SALA-9B; Nemotron/Falcon are not strict GQA + linear-
> attention matches and are no longer part of the main suite.

## Decision

The active workload suite replaces Qwen3-8B, Qwen3-14B, and Llama-3.1-8B with
three modern hybrid models:

| Model | Token mixing | Full-attention organization | FP8 weight estimate |
|---|---|---|---:|
| Qwen3.5-9B | 24 Gated-DeltaNet + 8 full-attention layers | 16 Q / 4 KV heads, head dim 256 | 8.987 GiB |
| NVIDIA-Nemotron-Nano-9B-v2 | 28 Mamba-2 + 4 full-attention + 24 FFN-only positions | 40 Q / 8 KV heads, head dim 128 | 8.279 GiB |
| Falcon-H1R-7B | 44 parallel Mamba-2 + attention blocks | 12 Q / 2 KV heads, head dim 128 | 7.069 GiB |

All three are dense rather than MoE. Qwen3.5 contributes gated delta-rule state,
Nemotron contributes sequential Mamba-2/attention/FFN layers, and Falcon
contributes parallel attention+Mamba blocks. This gives architectural diversity
without exceeding the memory budget. Qwen3.5 vision and MTP are excluded from
the initial text-only event-model scope; the conservative Qwen weight estimate
below still uses the full 9.65B checkpoint.

Official configurations:

- Qwen3.5-9B: https://www.modelscope.cn/models/Qwen/Qwen3.5-9B/resolve/master/config.json
- Nemotron-Nano-9B-v2: https://hf-mirror.com/nvidia/NVIDIA-Nemotron-Nano-9B-v2/raw/main/config.json
- Falcon-H1R-7B: https://www.modelscope.cn/models/tiiuae/Falcon-H1R-7B/resolve/master/config.json
- Nemotron architecture report: https://arxiv.org/abs/2508.14444
- Falcon-H1R report/release: https://arxiv.org/abs/2601.02346

## Capacity audit at the largest active workload

Workload axes remain `B={1,2,4,8}` and paired `Lin=Lout={256,512,1024}`.
The capacity check uses `B=8` and total resident context `Lin+Lout=2048`.
Weights and KV cache use FP8 (1 byte/element); recurrent state uses FP32
(4 bytes/element). Convolution state, quantization scales, runtime workspaces,
and allocator overhead are not included in the subtotal and must be added to
the eventual WorkloadIR capacity contract.

Formulas:

```text
weight_GiB = parameter_count × 1 / 2^30
KV_bytes   = B × context × L_full × 2 × H_KV × D_head × 1
state_bytes = B × L_recurrent × H_state × D_state × D_value × 4
```

| Model | FP8 weights | FP8 KV cache | FP32 recurrent state | Subtotal | 16 GiB headroom |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 8.987 GiB | 256 MiB | 384 MiB | 9.612 GiB | 6.388 GiB |
| Nemotron-Nano-9B-v2 | 8.279 GiB | 128 MiB | 1120 MiB | 9.498 GiB | 6.502 GiB |
| Falcon-H1R-7B | 7.069 GiB | 352 MiB | 1056 MiB | 8.444 GiB | 7.556 GiB |

Therefore all three models fit the 4×4 GiB stack at every active workload with
substantial margin. This is a static capacity result, not a latency, energy, or
accuracy claim. FP8 is the hardware evaluation policy; it is not asserted that
every official checkpoint is released in FP8.

## Precision boundary

FP8 weights/activations and BF16 vector/SFU arithmetic remain the default.
Qwen3.5 officially specifies `mamba_ssm_dtype=float32`; recurrent state and
critical recurrence accumulation therefore remain FP32 unless a separately
validated numerical approximation is introduced. The new model suite must not
be described as an FP8/BF16-only exact reproduction of the official models.

## Archive and next gate

All retired dense-GQA experiment outputs, runners, coupled tests, process notes,
and the old DRAMStacker manuscript were moved to
`archive/dense_gqa_legacy_20261112/`. Their rankings and performance numbers are
not valid for this suite.

The next gate is a real text-backbone WorkloadIR for one Qwen3.5-9B GDN block
and one full-attention block, followed by Nemotron Mamba-2 and Falcon parallel
hybrid blocks. MACs, state bytes, KV bytes, convolution state, and dependency
edges must match independent analytical counts exactly before any new DSE.
