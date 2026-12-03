# Ramulator 2.1 adapter for TVSim_core

This folder vendors [Ramulator 2.1](https://github.com/CMU-SAFARI/ramulator2). `tvsim_core` integrates its Python API through `tvsim_core.memory.ramulator` and the shared event kernel; hardware parameters come from `tvsim_core/inputs/hardware_config/`.

## Purpose

Ramulator provides memory-controller behavior, including FR-FCFS scheduling, refresh, row-buffer hits/misses, bank/channel contention and per-request latency distributions. It is used to check analytical bandwidth queues against command-timed DRAM requests.

## Files

| File | Description |
|---|---|
| `ramulator2/` | Vendored Ramulator source and Python bindings, restored according to `third_party/README.md`. |
| `../../tvsim_core/memory/ramulator.py` | LPDDR5 simulation factory and event adapter. |
| `../../tvsim_core/memory/hb_wmem_hbm3_proxy.py` | Explicitly labeled HBM3 proxy for sensitivity studies. |

## Build Ramulator 2.1

Ramulator 2.1 needs a C++20 compiler and CMake 3.14+. Use the project-local Python environment:

```bash
cd third_party/ramulator/ramulator2
cmake -S . -B build-python \
  -DPython_EXECUTABLE="$PWD/../../.tools/tvsim-env/bin/python"
cmake --build build-python --target _ramulator -j
../../.tools/tvsim-env/bin/python -m pip install -e .
```

## Usage

Select Ramulator for LPDDR5 explicitly:

```bash
.tools/tvsim-env/bin/python -m tvsim_core wan \
  --workload simulator_tests/tvsim1_wan/fixtures/wan_micro.json \
  --hardware modeled_asic_3d \
  --lpddr5-backend ramulator \
  --no-trace
```

## Mapping notes

| TVSim memory space | Ramulator model |
|---|---|
| LPDDR5 | Command-timed LPDDR5-6400 |
| HB-WMEM | Analytical/fixed model by default; optional labeled HBM3 proxy |
| Global SRAM | TVSim banked-SRAM resource |
| Per-core local SRAM | TVSim banked-SRAM resource |

## Limitations

- HB-WMEM is not modeled as a command-accurate standard DRAM; HBM3 is only a labeled bandwidth/latency proxy.
- Ramulator receives TVSim memory requests but does not model the on-chip SRAM hierarchy.
- Case-study defaults use the configured analytical/fixed backend; Ramulator is the DRAM-validation backend.
- Small-prefix request replay must not be described as full-trace iterative NoC/DRAM co-simulation.
