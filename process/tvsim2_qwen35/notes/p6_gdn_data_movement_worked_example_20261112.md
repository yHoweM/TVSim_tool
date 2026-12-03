# P6 — GDN worked example: exact tensors, state updates, and data movement

Date: 2026-11-12

Scope: Qwen3.5-9B, B=8, L=1024, 16 cores, two 64×64 SAs/core. This expands P5
at the level of one batch, one core, one K-head/V-head pair, and one 64-token
chunk. Equations follow the official Qwen3.5 implementation. Official reference
code converts GDN recurrence inputs/state to FP32; FP8 storage plus BF16/FP32
hardware arithmetic is an implementation policy that must not be confused with
bit-exact official execution.

## 1. First understand the state: it is a learned associative memory

For one batch and one V head:

- `k_t[128]`: address being written;
- `v_t[128]`: desired value;
- `q_t[128]`: address being read;
- `beta_t`: scalar in `(0,1)`, update strength;
- `g_t`: scalar log decay, so `alpha_t=exp(g_t)` is in `(0,1)`;
- `S_t[128,128]`: FP32 matrix state, 64 KiB.

The state row index is the key dimension and the column index is the value
dimension. `S[i,j]` describes how key component i contributes to value component j.

For each decode token, with L2-normalized Q/K and `q=q_norm/sqrt(128)`:

```text
1. S       ← alpha × S                         # decay old memory
2. kv_mem  ← k^T S                             # what value does old S predict?
   kv_mem[j] = Σ_i k[i] × S[i,j]
3. delta   ← beta × (v - kv_mem)               # prediction error
4. S       ← S + k × delta^T                   # rank-1 correction
   S[i,j] += k[i] × delta[j]
5. y       ← q^T S                             # read updated memory
   y[j] = Σ_i q[i] × S[i,j]
```

This is why GDN is linear attention: no growing `[L,L]` score matrix and no
per-head KV history; instead, every token reads and updates a fixed 128×128 state.
The state is large enough that its bandwidth and residency still matter.

## 2. State split into four 64×64 tiles

Define:

```text
k = [k0,k1], q = [q0,q1], v = [v0,v1]     # each part has 64 elements
S = [[S00,S01],
     [S10,S11]]                            # each quadrant is 64×64 FP32=16 KiB
```

Then:

```text
kv_mem0 = k0^T S00 + k1^T S10
kv_mem1 = k0^T S01 + k1^T S11

S00 += k0 delta0^T    S01 += k0 delta1^T
S10 += k1 delta0^T    S11 += k1 delta1^T

y0 = q0^T S00 + q1^T S10
y1 = q0^T S01 + q1^T S11
```

All matrix tiles are 64×64, but decode has only one token row per head. Therefore
64×64 SA geometry does not imply high decode utilization; cross-head packing or a
D/vector engine remains necessary.

## 3. Concrete 64×64 projection movement before GDN

Consider one core, one batch, and the QKV projection for one 64-token tile:

```text
X[64,4096] × W_qkv[4096,4096] → QKV_local[64,4096]
```

The core's 4096 outputs contain Q=1024, K=1024, V=2048 columns. Storage:

- X: 256 KiB FP8;
- W_qkv: 16 MiB FP8;
- QKV_local: 256 KiB FP8;
- SA0 and SA1 each own N=2048 and 8 MiB of the weight matrix.

For one physical `N=64,K=64` tile:

```text
DMA/load W_tile[64,64] = 4 KiB FP8
SRAM/read X_tile[64,64] = 4 KiB FP8
SA compute = 64×64×64 = 262,144 MAC
accumulator[64,64] = 16 KiB FP32 or 8 KiB BF16
```

For one N=64 output tile, K=4096 requires 64 K-tiles. Accumulate locally and do
not write the partial accumulator after every K tile:

```text
weights/N-tile = 64 × 4 KiB = 256 KiB FP8
final output/N-tile = 4 KiB FP8 after scaling/conversion
```

There are 64 N-tiles/core for QKV, split as 32 per SA. Across all N-tiles, QKV
weights are 16 MiB/core. The same X tile can be reused across N-tiles. Whether a
weight tile is reused across multiple 64-token X tiles depends on the T/N loop
order; this determines both weight rereads and activation residency.

Z projection adds 8 MiB weights/core; beta/a add 64 KiB each/core. The GDN
out-projection half adds another 8 MiB/core.

## 4. What one core moves for a 64-token GDN chunk

For its batch, one core owns 8 K heads and 16 V heads:

| Tensor | Shape/core | FP8 bytes |
|---|---|---:|
| Q | `[64,8,128]` | 64 KiB |
| K | `[64,8,128]` | 64 KiB |
| V | `[64,16,128]` | 128 KiB |
| Z | `[64,16,128]` | 128 KiB |
| beta | `[64,16]` | 1 KiB |
| a/g input | `[64,16]` | 1 KiB |

For one K-head group, SA0 and SA1 process two V heads. Per head:

- Q/K: `[64,128]` = 8 KiB FP8 each; shared by the two SAs;
- V: `[64,128]` = 8 KiB FP8 per SA;
- beta/g: 64 values each per SA;
- S: 64 KiB FP32 per SA;
- Y: `[64,128]` = 8 KiB FP8 after recurrence and conversion.

A head pair therefore shares 16 KiB Q/K, consumes 16 KiB V, and owns 128 KiB
FP32 state. Z is used later by gated RMSNorm, not by the state update itself.

## 5. Chunked prefill: matrices and sizes per V head

Chunking does not change recurrence mathematics; it transforms 64 token updates
into matrix operations. For chunk c, define cumulative decay and pairwise decay:

```text
D[i,j] = exp(cum_g[i] - cum_g[j]), if i≥j; otherwise 0
Vβ = V × beta
Kβ = K × beta
```

Then form and solve the lower-triangular delta-rule system:

```text
T  = (Kβ @ K^T) ⊙ D             [64,64]
A  = (Q  @ K^T) ⊙ D             [64,64]
U  = triangular_solve(T,Vβ)      [64,128]
Kc = triangular_solve(T,Kβ×exp(cum_g)) [64,128]
```

The sequential chunk scan is:

```text
Vnew = U  - Kc @ S_previous       [64,128]
Y    = Qd @ S_previous + A @ Vnew [64,128]
Snext = gamma_chunk × S_previous + Kd^T @ Vnew [128,128]
```

`Qd`, `Kd`, and `gamma_chunk` are the decay-adjusted Q/K and whole-chunk decay.
The next chunk must consume Snext; there is no inter-chunk reordering for the
same head.

### Working-tensor byte sizes

| Shape | FP8 | BF16 | FP32 |
|---|---:|---:|---:|
| `[64,128]` Q/K/V/U/Kc/Vnew/Y | 8 KiB | 16 KiB | 32 KiB |
| `[64,64]` D/T/A | 4 KiB | 8 KiB | 16 KiB |
| `[128,128]` S | 16 KiB, if ever quantized | 32 KiB | 64 KiB |

The current design keeps S in FP32. Other working formats must be recorded per
operator rather than assumed to be identical.

### Main GEMM work per head per chunk

Excluding triangular solves, normalization, exp, and elementwise operations:

| Operation | MACs |
|---|---:|
| `Kβ @ K^T` | 524,288 |
| `Q @ K^T` | 524,288 |
| `Kc @ S` | 1,048,576 |
| `Qd @ S` | 1,048,576 |
| `A @ Vnew` | 524,288 |
| `Kd^T @ Vnew` | 1,048,576 |
| Total | 4,718,592 |

SA0/SA1 handle two V heads in parallel. Q/K can be shared, but beta/g differ by
V head, so T/D and the final state update are not identical across the two SAs.

## 6. State movement: distinguish DRAM, SRAM, and local buffers

For initial prefill, S starts at zero, so there is no old-state DRAM read. A
head-pair-outer/chunk-inner schedule can:

1. Allocate/clear 64 KiB state per SA;
2. Keep the two states local while processing all 16 chunks;
3. Write only the final 64 KiB/head to the persistent state store;
4. Reuse the local state buffer for the next head pair.

Per core, eight head pairs × two final 64 KiB writes = 1 MiB final state/core.
Across 16 cores this is 16 MiB/layer; 24 layers produce 384 MiB final state.

During decode with no cross-layer on-chip residency:

```text
per head: load 64 KiB + store 64 KiB = 128 KiB/step
per GDN layer: 8×32 heads ×128 KiB = 32 MiB/step
24 GDN layers: 768 MiB/step
```

If a layer's state remains on-chip across decode steps, that DRAM traffic is
removed, but SRAM reads/writes and arithmetic still occur. The event model must
not count state DRAM traffic and simultaneously assume unlimited free SRAM
residency.

## 7. Returning to the global layer flow

After each head's Y is produced:

```text
Y[64,16,128] on each core
 + Z[64,16,128]
 → per-head gated RMSNorm over 128 elements
 → FP8 Yg[64,2048] = 128 KiB/core
 → out_proj K-half [64,2048]×[2048,4096]
 → two-core reduction
 → residual [64,4096]
 → FFN
```

The critical difference from full attention is now explicit:

- Full GQA appends K/V for every token and reads a growing history.
- GDN keeps a fixed 64 KiB matrix per head and repeatedly updates it.
- Two SAs map naturally to two V heads sharing K in prefill, but decode M=1 and
  recurrent dependencies require separate utilization analysis.
