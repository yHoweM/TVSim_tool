# Equal-Caliber Mechanism Ablation (Wan2.1-1.3B)

**Workload**: wan2.1-1.3B, T=8190, H=1536, heads=12, FFN=8960, 1 block, 1 CFG, W step

## Invariants
- **Passed**: True

## Results
| Model | Makespan (us) | Ratio vs hierarchical dispatch | gemm_macs | memory_bytes |
|---|---:|---:|---:|---:|
| aggregate_roofline | 31245.41 | 0.053 | 566748524544 | 1599764992 |
| per_operator_roofline | 38342.58 | 0.065 | 566748524544 | 1599764992 |
| single_core_event_dispatch | 796440.26 | 1.343 | 566748524544 | 1599764992 |
| multicore_tile_scheduler | 80919.21 | 0.136 | 566748524544 | 1599764992 |
| banked_sram_contention | 80920.09 | 0.136 | 566748524544 | 1599764992 |
| noc_dma_contention | 80981.22 | 0.137 | 566748524544 | 1599764992 |
| offchip_bandwidth_queue | 110398.85 | 0.186 | 566748524544 | 1599764992 |
| ramulator_lpddr5 | skipped | — | — | — |
| hierarchical_dispatch | 592852.05 | 1.000 | 566748524544 | 1599764992 |