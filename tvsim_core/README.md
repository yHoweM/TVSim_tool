# TVSim_core

`tvsim_core` 是 TVSim_tool 唯一的仿真内核，覆盖事件调度、P/D 计算、SRAM、NoC、DMA、垂直 DRAM 通道、能耗、面积与热模型。TVSim1/Wan 与 TVSim2/Qwen3.5 不再维护重复内核。

## 实验目标

- Wan runner：`model_validation/runners/tvsim1_wan/`
- Qwen3.5 runner：`model_validation/runners/tvsim2_qwen35/`
- 共享内核测试：`simulator_tests/shared/`
- 目标特定测试：`simulator_tests/tvsim1_wan/`、`simulator_tests/tvsim2_qwen35/`
- 当前 Qwen3.5 图件：`process/tvsim2_qwen35/figures/candidates/`
- TVSim1 已发表论文：`published paper/`

## 硬件 profile

默认硬件 profile 为当前 Qwen3.5 配置。五份存在实质差异的 Wan 历史 profile 保存在 `inputs/hardware_config/tvsim1_wan/`：

```python
from tvsim_core.inputs import load_hardware_config

wan_hw = load_hardware_config("dram3d_stack", target="tvsim1_wan")
qwen_hw = load_hardware_config("dram3d_stack", target="tvsim2_qwen35")
```

CLI 使用 `python -m tvsim_core`。冻结证据的 `tvsim.*` schema 不随内核包名改变；实验目录统一使用 `tvsim1_wan` 和 `tvsim2_qwen35`，不再创建旧别名。
