# LLMCompass adapter for TVSim_core

This folder contains the bridge between `tvsim_core` and [Princeton LLMCompass](https://github.com/PrincetonUniversity/LLMCompass) (ISCA 2024).

## Purpose

Use LLMCompass's op-level models, including Matmul, Softmax and LayerNorm through SCALE-Sim, to estimate cycles for modeled accelerator configurations. The bridge preserves the native TVSim DAG/scheduler while allowing externally modeled operator timing to replace hand-coded formulas.

## Files

| File | Description |
|---|---|
| `LLMCompass/` | Pinned upstream LLMCompass repository; restored according to `third_party/README.md`. |
| `hardware_adapter.py` | Maps TVSim hardware JSON profiles to a LLMCompass `Device`. |
| `op_bridge.py` | High-level `estimate(op_name, shape, op_type, dtype)` wrappers. |
| `compare_ops.py` | Operator-level comparison entry point. |

Hardware profiles are maintained under `tvsim_core/inputs/hardware_config/`; the five preserved Wan variants are in the `tvsim1_wan/` subdirectory.

## Dependencies

Use the project-local environment. LLMCompass requires Python, `torch`, `scalesim`, `numpy` and `pandas`.

```bash
python -m venv --system-site-packages .tools/tvsim-env
.tools/tvsim-env/bin/python -m pip install scalesim==2.0.2 torch numpy pandas
```

## Usage

```python
from third_party.llmcompass.op_bridge import LLMCompassOpBridge

bridge = LLMCompassOpBridge("hardware.json")
cycles = bridge.estimate(
    op_name="qk_tile",
    shape={"M": 4096, "N": 4096, "K": 128},
    op_type="matmul",
    dtype="fp16",
)
print(cycles)
```

## Mapping notes

- TVSim `clusters × snpus_per_cluster` → LLMCompass `core_count`.
- TVSim `cim_macros_per_snpu` → LLMCompass `systolic_array_count` per core.
- TVSim `systolic_array.{height,width}` → LLMCompass `SystolicArray` geometry.
- TVSim `dcim_local_sram.kb_per_snpu` → per-core `SRAM_size`.
- TVSim `global_sram` → `l2_size` / `l2_bandwidth_per_cycle`.
- TVSim `hbf` aggregate bandwidth → LLMCompass `IOModule.bandwidth`.

## Limitations

LLMCompass models dense operators only. sageattn2pp approximations, Cache-DiT state management and Qwen3.5 GDN-specific scheduling remain in `tvsim_core`. The cost-model submodule is outside this adapter's operator-timing scope.
