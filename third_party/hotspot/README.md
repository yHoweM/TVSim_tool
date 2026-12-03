# HotSpot 7.0 adapter for TVSim_core

本目录为 `tvsim_core/energy/thermal.py` 的一维解析 RC 热模型提供第三方 HotSpot 交叉验证。当前 Qwen3.5 实验使用 `model_validation/runners/tvsim2_qwen35/` 中的风冷 runner；本页保留的九层堆叠配置属于早期交叉验证口径，不能与当前五通道 LPDDR5 proxy 的面积和带宽混用。

## 第三方工具

- **HotSpot 7.0**：https://github.com/uvahotspot/HotSpot
- 固定 commit：`f18831e48cef5d62580585cca0d7fab6c71bc3cc`（master，2022-08-09）。
- 构建：系统 g++，`cd HotSpot && make`，无需补丁，产出 `HotSpot/hotspot` 与 `HotSpot/hotfloorplan`。
- `HotSpot/` 是可从上游恢复的源码与构建目录，不作为项目自有源码入口。

## 目录内容

- `generate_configs.py`：从 `tvsim_core.energy.thermal.ThermalRCConfig` 派生 HotSpot 输入，保持 paired 参数一致。
- `configs/dram3d_stack.lcf`：九层堆叠，顺序为 die3/HB_3/die2/HB_2/die1/HB_1/die0/HB_0/logic。
- `configs/*.flp`：logic die 的 PE_Array、SRAM_Global、NoC_MC_Ctrl 三块，以及各 DRAM die 和 HB 界面。面积分解为 assumption，不是 P&R 结果。
- `configs/dram3d_stack.config`：64×64 grid、TIM/package 边界和集总对流配置。
- `runs/`：可重建的 ptrace/steady 中间文件，不属于冻结证据。

## 关键建模约定

1. **冷板使用集总 `r_convec`**，对应一维模型的 `1/(HTC·A)`；spreader/sink 使用近似零热阻占位层。
2. **spreader/sink 仅保留 1µm 名义外伸**，避免 HotSpot 按整个 sink 面积均摊热阻而引入非物理放大；零外伸又会除零。
3. **HB 界面层**用 3µm、k=6.25 W/mK 的等效层表示一维集总热阻，参数为 assumption。
4. **ptrace 只列有功耗层的 block**；无源 HB 层不占列。
5. **flp 相对路径按 HotSpot 进程 cwd 解析**，运行时以 `configs/` 为工作目录。

## 复跑

```bash
# 重新生成早期交叉验证配置
.tools/tvsim-env/bin/python -c \
  "from third_party.hotspot.generate_configs import write_stack_configs; write_stack_configs()"

# 当前 Qwen3.5 风冷稳态评估
.tools/tvsim-env/bin/python -m \
  model_validation.runners.tvsim2_qwen35.run_qwen35_air_thermal

# 当前 uncore 面积与额外功率敏感性
.tools/tvsim-env/bin/python -m \
  model_validation.runners.tvsim2_qwen35.run_qwen35_uncore_reevaluation
```

早期 `run_hotspot_xval.py` 不在当前快照中，不以本 README 伪造其可复跑性。当前 HotSpot 结果均为稳态平均功率模型，不包含瞬态、温度依赖漏电或热签核。
