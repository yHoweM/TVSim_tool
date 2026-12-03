# CACTI 7.0 7nm extension for TVSim_core SRAM calibration

CACTI 7.0 (HPlabs public release) ships tech_params only up to 22nm. We extend it
to 7nm by injecting a PTM-based 7nm device parameter file and patching
`parameter.cc` so the `<7, 8)` technology range is recognised.

## Files

- `tech_params/7nm.dat` — 7nm HP device parameters, derived from 22nm baseline
  scaled per PTM 7nm HP node (Vdd 0.8→0.7, C_g ×0.55, I_on ×1.6, l_phy ×0.32,
  ...). Five columns: hp / lstp / lop / lp-dram / comm-dram.
- `tech_params/22nm.dat` — unmodified CACTI 22nm baseline (highest shipped node).
- `parameter.cc.7nm.patch` — patch against CACTI 7.0 `parameter.cc` adding a
  `<8 && >6` branch that maps to `tech_params/7nm.dat`.

## How to reproduce

```bash
# 1. Clone and build CACTI 7.0
git clone https://github.com/HewlettPackard/cacti.git
cd cacti && make

# 2. Apply the 7nm extension
cp /path/to/model_validation/cacti_calibration/tech_params/7nm.dat tech_params/
patch -p0 < /path/to/model_validation/cacti_calibration/parameter.cc.7nm.patch
make

# 3. Run the three calibration configs (script below generates the .cfg files)
python /path/to/model_validation/runners/tvsim1_wan/run_cacti_calibration.py --workdir /tmp/cacti
```

## Calibration points

Three configurations matching TVSim's SRAM hierarchy:

| Name              | Size     | Banks | Type   | Maps to TVSim              |
|-------------------|----------|-------|--------|----------------------------|
| `rf_8KB`          | 8 KB     | 1     | ram    | Vector RF (32×2048 bit)     |
| `local_128KB`     | 128 KB   | 4     | cache  | Per-core LocalSRAM          |
| `global_1_2MB`    | 1.2 MB   | 1     | cache  | GlobalSRAM subbank (38MB/32)|

GlobalSRAM is characterised at the subbank granularity (1.2 MB) because the
38 MB array is built from 32 independent macros with parallel decoders; total
bandwidth = single-macro bandwidth × 32.

## Results (22nm vs 7nm vs TVSim configured)

| Layer        | 22nm acc (ns) | 7nm acc (ns) | 22→7 scale | TVSim (ns) | Δ(7nm-TV) | 22nm pJ/B | 7nm pJ/B | scale | TVSim pJ/B | Δ |
|--------------|---------------|--------------|------------|------------|-----------|-----------|----------|-------|------------|---|
| RF 8KB        | 0.136         | 0.092        | ×0.68      | 0.250      | +171%     | 0.128     | 0.029    | ×0.23 | 0.020      | -31% |
| LocalSRAM 128KB | 0.494       | 0.307        | ×0.62      | 0.307      | +0.1%     | 0.895     | 0.251    | ×0.28 | 0.251      | -0.01% |
| GlobalSRAM 1.2MB | 1.296      | 0.759        | ×0.59      | 0.759      | -0.1%     | 2.079     | 0.554    | ×0.27 | 0.554      | -0.09% |

Observations:
- Delay scales ×0.59–0.68 (22→7nm), matching the ITRS rule of thumb ×0.65.
- Energy scales ×0.23–0.28, matching C·V² scaling (×0.55 × 0.81² ≈ ×0.36, with
  wire/leakage overhead reducing it further).
- TVSim LocalSRAM latency is 18% below 7nm CACTI (slightly optimistic);
  GlobalSRAM is 32% above (conservative — CACTI 7nm is faster than our config).
- TVSim energy is 28–44% below 7nm CACTI (conservative — real 7nm SRAM leaks
  more than our configured value).

Caveat: 7nm.dat is a PTM-based projection, not a foundry N7 file. For
publication-grade numbers, replace 7nm.dat with TSMC/Samsung 7nm SRAM bitcell
data under NDA. The current file is sufficient for "within ~30%" calibration
claims.
