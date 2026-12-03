# Model validation and evidence

本目录保存校准输入、外部工具对照、可复算 runner 和机器可读证据；模拟器内核唯一，位于 `tvsim_core/`，测试统一位于 `simulator_tests/`。

| 路径 | 职责 |
|---|---|
| `runners/tvsim1_wan/` | TVSim1/Wan 复现 runner |
| `runners/tvsim2_qwen35/` | TVSim2/Qwen3.5 当前实验 runner |
| `runners/asap7_calibration/` | ASAP7/Yosys/OpenSTA 算术与物理探针 |
| `runners/shared/` | 跨目标 Timeloop 工具和证据清单 |
| `evidence/tvsim1_wan/` | TVSim1/Wan 冻结 JSON/CSV、日志和 trace |
| `evidence/tvsim2_qwen35/` | TVSim2/Qwen3.5 当前证据，按实验主题分目录 |
| `evidence/shared/` | 跨目标 manifest 和历史重组记录 |
| `reference_data/` | 审核过的论文、硬件、测量和仓库输入 |
| `cacti_calibration/` | CACTI 技术扩展与校准参数 |

runner 从文件位置解析仓库根目录，生成物写入对应 `evidence/` 子目录。当前 Qwen3.5 候选图件写入 `process/tvsim2_qwen35/figures/candidates/`。外部工具及适配器统一位于 `third_party/`。

路径迁移不得改变冻结证据的数值或 `tvsim.*` schema。Wan 差异硬件 profile 通过 `tvsim_core.inputs.load_hardware_config(name, target="tvsim1_wan")` 加载，默认 profile 用于 Qwen3.5。
