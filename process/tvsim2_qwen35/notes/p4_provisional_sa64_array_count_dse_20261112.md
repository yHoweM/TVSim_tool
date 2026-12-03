# P4 — Provisional 64×64 SA geometry and power-of-two array-count DSE

Date: 2026-11-12

## Decision

For the active hybrid-model NPU study, provisionally fix each systolic array to
64×64 FP8 inputs. Scan the number of arrays per core over:

```text
A ∈ {1,2,4,8}
```

This is a DSE starting point, not a claim that every configuration is physically
feasible or that the final design must use a 64×64 array. P/D separation remains
an independent architectural axis.

The choice aligns the logical token/chunk tile `T=64` with GDN chunking, full-
attention Q-row tiles, linear-layer M tiles, and 128/256-wide head dimensions.
Physical K/N tiling and state tiling still need their own schedules.

## Peak-compute scale at 500 MHz

One 64×64 array performs 4096 MAC/cycle. Counting two operations per MAC:

| Arrays/core | MAC/cycle/core | TOPS/core | 16-core aggregate TOPS |
|---:|---:|---:|---:|
| 1 | 4096 | 4.096 | 65.536 |
| 2 | 8192 | 8.192 | 131.072 |
| 4 | 16384 | 16.384 | 262.144 |
| 8 | 32768 | 32.768 | 524.288 |

These are peak numbers only. They do not include fill/drain, mapping loss,
recurrent dependencies, SRAM/NoC/DRAM backpressure, or decode underutilization.

## Required co-design checks

Each array-count point must regenerate or re-justify:

- weight/activation/output bank counts, capacities, and per-bank bit/cycle ports;
- SA fill/body/drain and output reduction throughput;
- NoC injection and tree-reduction demand;
- DRAM bandwidth and GDN/KV state traffic;
- SRAM, SA, vector/SFU, D-side, DMA, and NoC area/leakage;
- homogeneous versus P/D end-to-end TTFT, TPOT, energy, EDP, and temperature.

The 80–160 mm² footprint window and physical bank/NoC limits are filters, not
post-hoc labels. In particular, A=8 cannot win solely from peak TOPS if its SRAM
or NoC demand prevents the required schedule.
