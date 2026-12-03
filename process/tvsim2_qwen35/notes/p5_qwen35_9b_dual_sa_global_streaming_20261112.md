# P5 — Qwen3.5-9B global streaming with two 64×64 SAs per core

Date: 2026-11-12

Scope: B=8, Lin=Lout=1024, 16 cores, two 64×64 FP8 SAs per core. This is a
logical microarchitecture mapping for prefill and a functional reference for
decode. SRAM capacity and P/D separation are not frozen by this note.

## 1. Global partition: eight independent batch core-pairs

Organize the 16 cores as eight pairs. Pair `p` owns batch `b=p` for the current
layer. The two cores in a pair divide heads/channels; the two SAs inside each
core are independent workers, rather than splitting one GEMM's K dimension.

```text
Batch 0 → cores 0/1     Batch 1 → cores 2/3    ...    Batch 7 → cores 14/15
```

This mapping is common to GDN, full GQA, and FFN. Most reductions are therefore
within a two-core pair, not across all 16 cores.

| Operator | Full model per token tile | Each core owns | Core-pair total |
|---|---|---|---|
| GDN Q/K | 16 K heads, 32 V heads | 8 K heads + 16 V heads | all heads |
| GDN Z/beta/a | 32 V channels/gates | 16 V heads | all heads |
| GDN output | 4096 features | K-half of 2048 in out-proj | K=4096 |
| Full GQA | 16 Q + 4 KV heads | 8 Q + 2 KV heads | all heads |
| Full output gate | 16 heads | 8 heads | all heads |
| O projection | K=4096 | K-half of 2048 | K=4096 |
| FFN gate/up | N=12288 | N-half of 6144 | N=12288 |
| FFN down | K=12288 | K-half of 6144 | K=12288 |

For GDN, each core handles eight K heads and the two V heads associated with
each K head. SA0/SA1 process the two V heads of one pair and share the K tile.
For full GQA, each core handles two KV groups and all four Q heads in each group;
the two SAs process two Q heads at a time and reuse local K/V tiles.

## 2. Common 64-row streaming schedule

Use `T=64` as the logical token tile. L=1024 has 16 such tiles. For each layer:

```text
Residual tile X[b,64,4096]
 → pair RMSNorm statistics exchange
 → token mixer (GDN or full GQA)
 → out/O projection, two-core reduction
 → residual
 → pair RMSNorm statistics exchange
 → FFN gate/up, local SiLU×up
 → down projection, two-core reduction
 → residual/next layer
```

Each core-pair handles one batch, so its global X tile is `[64,4096]` = 256 KiB
FP8. Both cores need the normalized X rows for their respective output-channel
partitions; this is a pair broadcast/shared-SRAM read, not 16-core all-reduce.

The layer loop remains outside the token-tile loop. Within a layer, the exact
N-versus-T loop order is a DSE decision: N-outer improves weight reuse but needs
more activation residency; T-outer reduces activation residency but can reread
weights. The IR must expose this trade-off instead of assuming both zero weight
rereads and zero activation storage.

## 3. GDN layer on one core

### 3.1 Projection phase

For one `[64,4096]` X tile, one core produces its half:

| Output | Shape/core | FP8 size/core |
|---|---|---:|
| Q | `[64,8,128]` | 64 KiB |
| K | `[64,8,128]` | 64 KiB |
| V | `[64,16,128]` | 128 KiB |
| Z | `[64,16,128]` | 128 KiB |
| beta/a | `[64,16]` each | 1 KiB each |

Q/K/V are combined in one projection with N=4096/core; Z uses N=2048/core;
beta/a each use N=16/core. SA0 and SA1 consume independent N tiles. The small
beta/a projections have poor 64-column utilization and should be packed or
overlapped with another projection rather than presented as full-efficiency SA
work.

Q/K/V then pass through the core's half of the 8192-channel depthwise causal
convolution. The core keeps 4096 channels × three previous samples = 12 KiB FP8
convolution state for its batch. Q/K normalization and beta/g generation follow.

### 3.2 Recurrent chunk phase

The core owns 16 FP32 states, each `[128,128]` = 64 KiB, totaling 1 MiB for the
current GDN layer. Across 16 cores this is the full 16 MiB/layer state.

For each of eight K-head groups on the core:

```text
SA0: V head 2g   state S0[128,128]
SA1: V head 2g+1 state S1[128,128]
shared: K-head g tile and chunk-level factors
```

For a 64-token chunk, each SA executes 64×64-compatible pieces of:

- intra-chunk triangular/system terms;
- `Q[64,128] @ S[128,128]` inter-chunk read;
- `K_decayed[64,128] @ S[128,128]` for `v_new`;
- `Intra[64,64] @ v_new[64,128]` output;
- `K^T[128,64] @ v_new[64,128]` state update.

The two V heads are independent, but the internal operations and successive
chunks of each head are dependent. The schedule may overlap different head pairs,
but cannot reorder chunks of the same state.

After recurrence, each core has `Y[64,16,128]` = 128 KiB FP8 after gated RMSNorm
with local Z. It flattens to `[64,2048]` and computes:

```text
core 0/1 partial = [64,2048] × W_out_half[2048,4096]
pair sum         → [64,4096]
```

No 16-core attention reduction is required; only the core-pair output reduction.

## 4. Full-GQA layer on one core

Each core owns two KV heads and eight Q heads for its batch. For each 64-row Q
tile:

| Tensor | Shape/core | FP8 size/core |
|---|---|---:|
| Q | `[64,8,256]` | 128 KiB |
| output gate | `[64,8,256]` | 128 KiB |
| K | `[64,2,256]` | 32 KiB |
| V | `[64,2,256]` | 32 KiB |

If the current layer's complete K/V are resident, each is
`[1024,2,256]` = 512 KiB/core, so K+V = 1 MiB/core. This is optional residency:
streaming K/V reduces SRAM use but increases DRAM reads across Q tiles.

For each of the core's two KV groups, process four Q heads as two SA pairs:

```text
SA0/SA1: Q[64,256] × K^T[256,Ktile]
         → online softmax over Ktile={64,128,256}
         → P[64,Ktile] × V[Ktile,256]
         → O_head[64,256]
```

Ktile=64 gives a 4 KiB FP8 score tile per Q head. A BF16 `[64,256]` output
accumulator is 32 KiB/head; only the active SA pair requires live accumulators.
Completed heads are converted/stored as FP8 context tiles. After all eight local
heads, the core has `[64,2048]` context = 128 KiB FP8.

The O projection then uses the same pair decomposition as GDN out-projection:

```text
[64,2048] × W_O_half[2048,4096] on each core
→ pair reduction → [64,4096]
```

K/V are used directly from the local attention path and asynchronously appended
once to the unique DRAM KV cache. No Q/K/V write-then-read round trip is required
by this mapping.

## 5. FFN on one core-pair

For each 64-row tile, each core computes N=6144 halves:

```text
SA0/SA1 → matched gate/up [64,N_tile] pairs
         → SiLU(gate) × up
         → H_local[64,6144] logical half
```

H is not globally materialized. Each core directly consumes matched H tiles in:

```text
partial = H_local[64,6144] × W_down_half[6144,4096]
pair reduction → [64,4096]
```

The two SAs can either produce gate/up in parallel or process independent N tiles;
in both cases, gate/up pairing and down-K ownership must remain aligned.

## 6. What crosses SRAM, NoC, and DRAM

### On-chip SRAM

- current residual and normalized X tiles;
- active projection outputs and GDN Q/K/V/Z chunks;
- current-layer GDN state when residency is affordable (1 MiB/core);
- optional full-layer K/V residency (1 MiB/core);
- online-softmax accumulators and current context tiles;
- weight/output ping-pong buffers.

### NoC/shared memory

- pair broadcast of normalized X when both cores need the same rows;
- pair sum-of-squares exchange for RMSNorm;
- pair reduction for out/O/down outputs;
- repartition between head-owned context and projection K ownership.

There is no default 16-core QKV or attention reduction in this mapping.

### DRAM

- layer weights, with traffic determined by N/T loop order and weight residency;
- persistent 24-layer GDN recurrent and convolution states;
- unique KV cache for the eight full-attention layers;
- final outputs and any explicit capacity-forced activation spill.

## 7. Decode caveat

The same head ownership is functionally valid in decode, but each batch-pair then
has only M=1 row, leaving a 64-row SA poorly utilized. Decode therefore needs a
separate schedule: pack batches into wider M tiles, remap linear layers, use a
D-side/vector engine, or accept low SA utilization. This decode remapping and its
P↔D/shared-SRAM traffic must be evaluated before deciding P/D separation.

## 8. Acceptance checks

For one 64-row tile and then the complete layer, independently check MACs and
bytes for projections, convolution, GDN chunk recurrence, QK/PV, FFN, RMSNorm,
gates, residuals, pair reductions, state updates, and KV append/read. Repeat with
different N/T loop orders to quantify weight rereads versus activation residency.
Only then compare A=2 against A=1/4/8 or homogeneous versus P/D architectures.
