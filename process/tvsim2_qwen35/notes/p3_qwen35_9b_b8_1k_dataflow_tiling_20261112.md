# P3 — Qwen3.5-9B, B8, Lin=Lout=1024: dataflow and tiling contract

Date: 2026-11-12

Sources: official configuration and Hugging Face `modeling_qwen3_5.py`.
This note defines logical dataflow and example tiles. `T=64` below is an IR tile
used to expose dependencies. P4 subsequently adopts 64×64 as the provisional SA
geometry, while the physical K/N/state schedules and array count remain open.

## 1. End-to-end structure

The text backbone has 32 layers in eight repetitions of:

```text
GDN → GDN → GDN → Full GQA
```

Every token-mixing layer is followed by its SwiGLU FFN and residual path.
Embedding and final norm/LM-head bound the layer stack. During prefill, all
`B=8` sequences process `Lin=1024` prompt tokens and initialize GDN states and
full-attention KV caches. Decode then performs `Lout=1024` autoregressive steps;
the capacity audit uses final context 2048. The performance report must separately
define whether the first generated token is included in TTFT or the decode count.

The preferred activation path is tile-streaming: full layer activations do not
need to round-trip through DRAM. DRAM stores weights, unique persistent GDN
state/conv state, full-attention KV cache, and final outputs. SRAM/NoC carry the
current residual and operator tiles. Capacity overflow is an explicit spill case,
not silent default behavior.

## 2. Global prefill tensor sizes at B=8, L=1024

All tensors below are FP8 unless marked otherwise.

| Tensor | Logical shape | Total size |
|---|---|---:|
| Residual/X | `[8,1024,4096]` | 32 MiB |
| GDN Q or K | `[8,1024,16,128]` | 16 MiB each |
| GDN V or Z | `[8,1024,32,128]` | 32 MiB each |
| GDN b or a | `[8,1024,32]` | 0.25 MiB each |
| Full-attention Q | `[8,1024,16,256]` | 32 MiB |
| Full-attention output gate | `[8,1024,16,256]` | 32 MiB |
| Full-attention K or V | `[8,1024,4,256]` | 8 MiB each |
| FFN gate or up | `[8,1024,12288]` | 96 MiB each |
| FFN down output | `[8,1024,4096]` | 32 MiB |

These are logical totals, not required SRAM capacities. Tiles are consumed and
replaced; materializing every tensor simultaneously is neither necessary nor
intended.

## 3. One GDN layer

### Projection and convolution

```text
X [B,T,4096]
 ├─ in_proj_qkv: 4096 → 8192
 │    └─ Q [B,T,16,128], K [B,T,16,128], V [B,T,32,128]
 ├─ in_proj_z:   4096 → 4096 → Z [B,T,32,128]
 ├─ in_proj_b:   4096 → 32   → beta [B,T,32]
 └─ in_proj_a:   4096 → 32   → a [B,T,32]

Q/K/V → depthwise causal Conv1D, 8192 channels, kernel 4, SiLU
beta = sigmoid(b)
g = -exp(A_log) × softplus(a + dt_bias)
Q/K → per-head L2 normalization
```

The persistent convolution state has three previous samples for 8192 channels:
`[8,8192,3]`, 192 KiB/layer in FP8. It is small compared with recurrent state but
must still appear in WorkloadIR and decode traffic.

### Recurrent state and chunk dataflow

Each batch and V head owns an FP32 matrix:

```text
S[b,h] : [128,128] = 64 KiB
```

A GDN layer therefore has `8×32×64 KiB = 16 MiB` recurrent state; all 24 layers
hold 384 MiB. State is fixed with respect to context length, unlike KV cache.

For an example chunk `T=64`, L=1024 is divided into 16 sequential chunks. Within
each chunk, Q/K/V tiles produce intra-chunk terms; the previous state contributes
inter-chunk output; then the chunk updates S. The next chunk depends on the new S,
so chunks of one `(batch,V-head)` cannot be reordered or made fully parallel.
Different batches and heads remain parallel.

The official chunked equations include, in simplified form:

```text
inter_chunk = Q_chunk @ S_previous
v_new       = V_transformed - K_decayed @ S_previous
Y_chunk     = inter_chunk + Intra_chunk @ v_new
S_next      = decay × S_previous + K_chunk^T @ v_new
```

Consequently, a useful state tile is `[64,64]` FP32 (16 KiB), four tiles per head;
a full `[128,128]` head state is 64 KiB. Tiling the state does not remove the
chunk dependency.

After recurrence:

```text
Y [B,T,32,128]
 → per-head gated RMSNorm with Z
 → flatten [B,T,4096]
 → out_proj [4096,4096]
 → residual add
```

No full `[L,L]` attention matrix exists in a GDN layer.

## 4. One full-GQA layer

```text
X [B,T,4096]
 ├─ q_proj: 4096 → 8192
 │    └─ Q [B,T,16,256] + output gate [B,T,16,256]
 ├─ k_proj: 4096 → 1024 → K [B,T,4,256]
 └─ v_proj: 4096 → 1024 → V [B,T,4,256]

Q/K → QK RMSNorm → partial RoPE on 64 of 256 dimensions
Q heads {4g,...,4g+3} share KV head g
QK^T → causal online softmax → ×V
 → multiply by sigmoid(output gate)
 → flatten [B,T,4096]
 → o_proj [4096,4096]
 → residual add
```

For a Q-row tile of 64 and KV-column tile of 64/128/256, online softmax keeps only
running max/sum and the `[64,256]` output accumulator per Q head. It never needs
to materialize the global score tensor. At L=1024, materializing scores for all
`B×16` heads would cost 128 MiB in FP8 and should not be the default dataflow.

Each full layer writes a unique KV cache of 16 MiB at prefill. Eight such layers
produce 128 MiB at L=1024 and 256 MiB at final context 2048. Local attention may
consume K/V directly while asynchronously appending the unique cache; Q/K/V do
not need a DRAM write-then-read round trip.

## 5. FFN after every token mixer

```text
X [B,T,4096]
 ├─ gate_proj [4096,12288] ─ SiLU ─┐
 └─ up_proj   [4096,12288] ────────┴─ elementwise multiply
                                      → H [B,T,12288]
                                      → down_proj [12288,4096]
                                      → residual add
```

Gate/up tiles should be produced in matched `[T,N_tile]` pairs and immediately
combined. H is partitioned according to down-projection K ownership, avoiding a
full 96 MiB intermediate per activation in DRAM.

## 6. Example logical tiling and 16-core mapping

These mappings expose parallelism without freezing array geometry:

- Linear layers: tile token rows by T=64; tile output columns N; split reduction
  K only when NoC reduction cost is amortized. The physical SA may subdivide T/N/K
  differently.
- GDN: pair the two V heads sharing one K head. There are `8×16=128` such pair
  tasks per chunk, or eight pair tasks/core on 16 cores. This corresponds to 16
  V-head states/core and 1 MiB FP32 state/core for the current layer.
- Full GQA: there are `8×4=32` KV groups and four Q heads/group. Broadcast one
  KV tile to the four cores processing its Q heads; do not serialize Q fan-out.
- Attention→O projection: gather/repartition completed context columns so O's
  K=4096 reduction can be partitioned across cores; include this NoC/shared-SRAM
  transition explicitly.
- FFN gate/up→down: distribute H columns according to down K ownership and apply
  SiLU×up locally before down-projection.

## 7. Decode at B=8

At one decode step, the residual is only `[8,1,4096]` = 32 KiB FP8. Each GDN layer
must read/update/write 16 MiB FP32 recurrent state, giving 768 MiB of state read+
write traffic across 24 layers if no cross-step on-chip residency is available.
At context 2048, eight full layers read 256 MiB FP8 KV per step and append only
128 KiB of new KV. Weight streaming is also incurred every step.

Therefore decode cannot be modeled as only tiny GEMMs: weight traffic, recurrent
state traffic, and KV reads coexist. Whether these engines belong in a separate
D-side must be decided from this end-to-end traffic and utilization, not from the
old dense-attention assumption.

## 8. Required audits before performance simulation

For each operator and tile schedule, independently verify:

- projection/FFN MACs and weight bytes;
- GDN chunk terms, state read/modify/write, convolution state and dependencies;
- full-attention QK/PV MACs, online-softmax state, unique KV reads/writes;
- no materialized full scores or unnecessary QKV/context DRAM round trips;
- exact residual, gated RMSNorm, output-gate and partial-RoPE operations;
- per-core SRAM residency, bank ports, NoC reduction/repartition and DRAM traffic.

Only after MAC and byte errors are exactly zero should this dataflow drive array
geometry, P/D separation, or end-to-end DSE decisions.
