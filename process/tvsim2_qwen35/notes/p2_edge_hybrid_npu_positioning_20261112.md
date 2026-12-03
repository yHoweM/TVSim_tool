# P2 — Current positioning: 16 GiB 3D-stacked edge NPU for hybrid LLMs

Date: 2026-11-12

This note supersedes the model-set decision in P1. P10 subsequently establishes
the provisional 8-core, one-128×128-SA/core, 64-channel/4.096-TB/s baseline;
older 16-core/multi-64×64 demos are historical references. P/D separation remains
an open question rather than a claimed benefit.

## Target and application

The project targets a standalone edge NPU for automotive, robotics, and smart
devices, rather than a small NPU IP block inside a smartphone SoC. The current
process and operating assumptions remain 7 nm, 500 MHz, and air cooling; these
are evaluation assumptions, not signoff results.

The research object is a four-die 3D DRAM stack integrated with the NPU:

- 32 Gb per DRAM die, treated as 4 GiB/die in capacity accounting;
- four dies, 16 GiB total;
- nominal logic/package footprint: 80–160 mm²;
- per-die density: `32 / A_logic` Gb/mm², hence 0.4–0.2 Gb/mm² over the area range.

| Footprint | Density |
|---:|---:|
| 80 mm² | 0.400 Gb/mm² |
| 100 mm² | 0.320 Gb/mm² |
| 128 mm² | 0.250 Gb/mm² |
| 160 mm² | 0.200 Gb/mm² |

If decimal 16 GB is intended instead of 16 GiB, the total is 14.90 GiB. The
current models fit either convention, but all future evidence must state its
unit convention explicitly.

## Workloads

- Primary: Qwen3.5-9B text backbone, 24 Gated-DeltaNet + 8 full-GQA layers.
- Secondary: MiniCPM-SALA-9B, 24 Lightning-Attention + 8 InfLLM-V2/GQA layers.
- Qwen3.5-4B is optional for parameter-scale sensitivity, not a main result.
- `B = {1,2,4,8}`.
- Paired `Lin = Lout = {256,512,1024}`; 12 workload points per model.
- Text-only inference; Qwen vision encoder and MTP are outside the initial scope.
- At the active maximum total context of 2048, SALA's attention layers use their
  dense path because `dense_len=8192`; sparse top-k execution is not yet claimed.

The default numerical policy is FP8 weights/activations and BF16 vector/SFU
arithmetic. Qwen recurrent state and critical recurrence accumulation remain
FP32 unless a separately validated approximation is introduced. FP8 is a
hardware evaluation policy, not an accuracy-validation claim.

At `B=8, Lin+Lout=2048`, the static weights+KV+FP32-state estimates are about
9.61 GiB for Qwen3.5-9B and 8.82 GiB for MiniCPM-SALA-9B. Both fit with margin;
runtime workspace and quantization metadata still belong in the final capacity
contract.

## Research questions now open

### 1. Systolic-array geometry and count

The earlier 64×64 demos were initially historical references. P4 subsequently
establishes 64×64 as the provisional DSE geometry and scans `{1,2,4,8}` arrays
per core; this remains subject to physical and end-to-end filtering. At
500 MHz, one FP8 array provides the following peak compute, counting two ops per
MAC:

| Geometry | MAC/cycle | Peak per array |
|---|---:|---:|
| 32×32 | 1024 | 1.024 TOPS |
| 64×64 | 4096 | 4.096 TOPS |
| 128×128 | 16384 | 16.384 TOPS |

Array geometry, arrays/core, SRAM banking, NoC width, and DRAM bandwidth must be
co-designed. A larger array is not automatically better: GDN/Lightning state
updates, low-batch decode, reduction, and NoC/DRAM backpressure can reduce its
utilization.

### 2. Whether P/D separation is justified

P/D separation is now a hypothesis to test, not an architectural premise. Only
25% of layers in both primary models use full/sparse GQA, so a decode-only
attention engine may have low utilization unless it also accelerates recurrent
state updates efficiently.

At minimum, compare under the same area and memory constraints:

- Homogeneous: SA + vector/SFU executes projections, FFN, recurrent updates,
  and attention; no dedicated D-side tree.
- P/D: P-side SA handles GEMM-dominated work; D-side handles decode attention
  and GDN/Lightning recurrent updates, with explicit P↔D/shared-SRAM traffic.

The comparison must include idle area, leakage, data-exchange cycles/energy,
NoC contention, and the cost of recurrent-state read/modify/write. P/D wins only
if it improves end-to-end Pareto results after these costs, not merely because
attention and linear layers run on different modules.

## Current stage and next gate

The project is at architecture specification and design-space definition. Old
dense-GQA DSE rankings cannot select the new hardware. Before a large DSE:

1. Build exact Qwen GDN and full-GQA WorkloadIR, then SALA Lightning and dense-GQA
   WorkloadIR; independently verify MACs and all state/KV/weight bytes.
2. Derive per-operator compute, SRAM capacity/bandwidth, NoC, and DRAM lower bounds.
3. Define area-matched homogeneous and P/D candidates, including physical bank
   organization and shared-memory requirements.
4. Run coarse prefill/decode screening, then fine event simulation for finalists.
5. Rank by TTFT, TPOT, energy/EDP, footprint, and air-cooled temperature; freeze
   an architecture only after these results and their sensitivity are available.
