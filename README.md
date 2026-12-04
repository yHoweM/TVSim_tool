# TVSim_tool

TVSim_tool 是一个面向 AI 加速器的可复现仿真与验证项目。仓库以唯一的 **`tvsim_core`** 为事件驱动内核，将仿真内核与具体模型、硬件配置和实验流程分离，当前支持两类研究目标：

- **TVSim1 / Wan**：面向 Wan2.1、TinyDiT 和 Cache-DiT 的事件驱动仿真，对应已发表的 JSA 论文。
- **TVSim2 / Qwen3.5**：面向 memory-stacked edge accelerator 的 DSE、离散事件、NoC/DRAM 后端、能耗、面积和风冷热评估。

TVSim2 当前工作题目为 **TVSim2.0: A Thermal-Aware Vertical Simulation Framework for Design Space Exploration of Memory-Stacked Edge Accelerators**。

## 主要能力

- 确定性的 `EventKernel` 与 `Accepted/Retry` 反压契约，支持可重放的事件调度。
- PE/systolic array、D-tree、vector/SFU、SRAM、DMA、NoC 和多存储地址空间建模。
- 可插拔 PE 与内存后端，包括 analytical、SCALE-Sim、Ramulator 和显式标注的 HBM3 proxy。
- WorkloadIR、硬件 JSON profile、调度策略和实验 runner 分离，不为不同模型复制仿真内核。
- DSE、能耗/面积估算、ASAP7 综合与 STA、HotSpot 稳态热评估及机器可读证据清单。

这些结果是**架构模型和验证证据**，不是 RTL、实测芯片、P&R 或热签核结果。

## 仓库导航

### 仿真内核

| 路径 | 内容 |
|---|---|
| `tvsim_core/engine/` | 事件、优先级、确定性推进、stall 和 trace |
| `tvsim_core/arch/` | PE、D-engine、SRAM、NoC、DMA、vector 和资源图 |
| `tvsim_core/memory/` | 内存接口、路由、LPDDR5、3D DRAM、HBM3 proxy 和 Ramulator 适配 |
| `tvsim_core/dispatch/` | Wan/LLM 调度、Cache-DiT、驻留和 tile 执行 |
| `tvsim_core/lowering/` | GEMM、attention、vector 与任务内存计划 |
| `tvsim_core/ir_generator/` | WorkloadIR 及 Wan、Qwen、TinyDiT 负载生成 |
| `tvsim_core/energy/` | 能耗、ERT、热模型和空气冷却配置 |
| `tvsim_core/area/` | LLMCompass、ASAP7 和面积估算 |
| `tvsim_core/inputs/` | 硬件/负载 JSON；Wan 差异 profile 位于 `hardware_config/tvsim1_wan/` |
| `tvsim_core/targets/` | 可复用的目标系统案例 |

### 实验、证据与文档

| 路径 | 内容 |
|---|---|
| `model_validation/runners/tvsim1_wan/` | Wan/TinyDiT、SCALE-Sim、Ramulator 和系统级复现脚本 |
| `model_validation/runners/tvsim2_qwen35/` | Qwen3.5 DSE、事件、NoC/DRAM 回灌、热评估和候选汇总 |
| `model_validation/runners/asap7_calibration/` | ASAP7/Yosys/OpenSTA 算术、D-tree、vector 和 SFU 探针 |
| `model_validation/runners/shared/` | 跨目标工具与 evidence manifest 生成器 |
| `model_validation/evidence/tvsim1_wan/` | Wan 的冻结 JSON、CSV、日志和 trace |
| `model_validation/evidence/tvsim2_qwen35/` | Qwen3.5 的实验结果、候选证据和后端记录 |
| `model_validation/evidence/shared/` | 哈希清单、目录迁移记录和命名审计 |
| `model_validation/reference_data/` | 审核过的外部论文、硬件和测量输入 |
| `model_validation/cacti_calibration/` | CACTI 7nm 扩展与 SRAM 校准参数 |
| `simulator_tests/shared/` | 共享内核、配置和目录结构契约测试 |
| `simulator_tests/tvsim1_wan/` | Wan 单元、集成、smoke 和架构契约测试 |
| `simulator_tests/tvsim2_qwen35/` | Qwen3.5 单元与 smoke 测试 |
| `process/tvsim1_wan/` | Wan 历史实验与审稿过程记录 |
| `process/tvsim2_qwen35/notes/` | 按 P 编号的 Qwen3.5 阶段报告和互动记录 |
| `process/tvsim2_qwen35/figures/candidates/` | 当前候选 Pareto 与面积分解图 |
| `third_party/` | 外部工具、项目自有适配器、补丁和恢复说明 |
| `hardware_intuition_composition_for_agent/` | AI 加速器领域 skill、2D/3D 项目评审规则与定期文献监测 |
| `published paper/` | 已发表 TVSim/JSA 论文 PDF |

各主要目录另有局部 README：[`tvsim_core`](tvsim_core/README.md)、[`model_validation`](model_validation/README.md)、[`simulator_tests`](simulator_tests/README.md)、[`third_party`](third_party/README.md)。

## 环境与快速开始

要求 Python 3.10+。依赖安装在项目目录内，不修改系统 Python：

```bash
python -m venv --system-site-packages .tools/tvsim-env
.tools/tvsim-env/bin/python -m pip install \
  pytest numpy pandas matplotlib scalesim==2.0.2
```

`--system-site-packages` 用于复用服务器已有的科学计算包；干净环境可以省略该选项。LLMCompass 的额外依赖和 Ramulator、BookSim2、HotSpot、ASAP7 的构建方式见 [`third_party/README.md`](third_party/README.md)。

检查 CLI 和完整测试：

```bash
.tools/tvsim-env/bin/python -m tvsim_core --help
.tools/tvsim-env/bin/python -m pytest -q
```

当前回归基线为 **632 项收集、628 通过、4 跳过**。也可以分组执行：

```bash
.tools/tvsim-env/bin/python -m pytest -q simulator_tests/shared
.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim1_wan
.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit
```

## 硬件配置与实验入口

默认加载当前 Qwen3.5 硬件 profile。五份存在实质差异的 Wan 历史 profile 被保留，并通过显式目标参数加载：

```python
from tvsim_core.inputs import load_hardware_config

wan_hw = load_hardware_config("dram3d_stack", target="tvsim1_wan")
qwen_hw = load_hardware_config("dram3d_stack", target="tvsim2_qwen35")
```

重建 TVSim2 当前候选汇总和 uncore 敏感性证据：

```bash
.tools/tvsim-env/bin/python -m \
  model_validation.runners.tvsim2_qwen35.run_tvsim2_final_assessment

.tools/tvsim-env/bin/python -m \
  model_validation.runners.tvsim2_qwen35.run_qwen35_uncore_reevaluation
```

生成证据哈希清单：

```bash
.tools/tvsim-env/bin/python -m \
  model_validation.runners.shared.generate_evidence_manifest
```

## 当前 TVSim2 结果入口

当前综合面积与能耗约束的**高吞吐推荐**为 `p4_sa1_d16t16_fixed_prefill`：mixed 服务吞吐 **54.392963 token/s**，P82 标称 logic 面积 **83.218998 mm²**。`p1_sa1_d8t16_fixed_prefill` 保留为低面积、低能耗均衡备选；P84 已补齐 `p8_sa2_d4t8_p_only_fair` 的专属后端与热证据，后者以 **55.209097 token/s** 作为当前 P67 服务模型的最高吞吐对照，但因面积和能耗代价不被推荐。这些是当前探索范围内的候选，不构成全 trace 闭环吞吐保证，也不是全局最优或冻结芯片。

- [候选评估报告](process/tvsim2_qwen35/notes/p79_TVSIM2_最终候选评估包_20261202.md)
- [uncore 重估与热敏感性](process/tvsim2_qwen35/notes/p82_Qwen35_uncore重估与高吞吐热敏感性_20261202.md)
- [P8/P-only 精细与热评估](process/tvsim2_qwen35/notes/p84_Qwen35_P8Ponly完整精细与风冷评估_20261203.md)
- [汇总证据 JSON](model_validation/evidence/tvsim2_qwen35/tvsim2_final_assessment/tvsim2_final_assessment_v1.json)
- [研究推进与互动记录](process/tvsim2_qwen35/notes/TVSIM2_研究推进与互动记录_20261202.md)
- [README 与命名一致性审计](process/tvsim2_qwen35/notes/p83_TVSIM_core_README与命名一致性审计_20261202.md)

## 证据与复现约定

- `runners/` 保存可执行流程，`evidence/` 保存机器可读结果，`process/` 保存解释和决策，`simulator_tests/` 锁定契约。
- 新结果只写入 `tvsim1_wan` 或 `tvsim2_qwen35` 规范目录，不创建旧实验别名。
- 冻结证据的 `tvsim.*` schema 独立于 Python 包名；路径迁移不得改变数值结果。
- 小前缀 NoC/DRAM 回灌、插值 DSE、平均功率 HotSpot 和解析面积不得描述为全 trace 协同仿真、实测功耗、P&R 或热签核。
- 部分早期 `experiments/` 脚本不在当前快照中；对应冻结证据不等于可以重新执行，缺失项在迁移记录中显式标注。

## 参考论文

- **论文：** TVSim: An event-driven simulator for text-to-video diffusion transformer inference accelerators
- **作者：** Yunhao Ma, Shijie Liu, Boyang Ma, Xiang Li, Wanting Wen, Wanyi Jia, Yonghong Tian, Huihui Zhou, Fengwei An
- **期刊：** *Journal of Systems Architecture*, **182** (2027), 104090
- **DOI：** [10.1016/j.sysarc.2026.104090](https://doi.org/10.1016/j.sysarc.2026.104090)
- **本地全文：** [TVSim/JSA 论文 PDF](<published paper/TVSim: An event-driven simulator for text-to-video diffusion transformer.pdf>)

```bibtex
@article{ma2027tvsim,
  author  = {Ma, Yunhao and Liu, Shijie and Ma, Boyang and Li, Xiang and
             Wen, Wanting and Jia, Wanyi and Tian, Yonghong and
             Zhou, Huihui and An, Fengwei},
  title   = {TVSim: An event-driven simulator for text-to-video diffusion
             transformer inference accelerators},
  journal = {Journal of Systems Architecture},
  volume  = {182},
  pages   = {104090},
  year    = {2027},
  doi     = {10.1016/j.sysarc.2026.104090}
}
```

## 发布说明

当前尚未添加项目许可证。公开复用前需要确认许可证、第三方工具条款和论文 PDF 的再分发权限。大型 trace、netlist 和构建中间文件应根据发布目标选择纳入 Git、Release 附件或外部存储。
