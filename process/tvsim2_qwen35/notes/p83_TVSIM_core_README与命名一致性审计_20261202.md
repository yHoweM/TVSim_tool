# P83 — TVSim_core README与命名一致性审计

## 目的

统一单内核后的文档、文件路径和实验目标名称，消除旧包名、旧实验别名及失效复跑命令，保证以后回看和开源时能够从 README 正确定位代码、证据和图件。

## 审计范围

- 唯一内核：`tvsim_core/`。
- 实验目标：`tvsim1_wan/`、`tvsim2_qwen35/`。
- 根目录、内核、model validation、测试和第三方工具的全部10份 README。
- 全部项目路径；排除 `.git`、`.tools`、`.pytest_cache`、CUDD 构建树和 Python cache。

## 修正内容

- 更新根目录和全部子目录 README，统一 `tvsim_core`、目标目录、配置接口和隔离 Python 环境。
- Ramulator 示例改为 `python -m tvsim_core` 和 `simulator_tests/tvsim1_wan/fixtures/wan_micro.json`。
- ASAP7、LLMCompass、HotSpot 的适配器路径和复跑入口改为当前目录。
- 候选图件目录统一为 `process/tvsim2_qwen35/figures/candidates/`。
- 早期 figure schema `hybrid3d.qwen35_a4_demo_area.v1` 改为 `tvsim2_qwen35.qwen35_a4_demo_area.v1`；其他 `tvsim.*` schema 不变。
- 保留用户新增的 `published paper/`，根 README 和证据 manifest 已纳入该论文入口。

## 审计结果

- 扫描路径：**109180**。
- 旧目录名匹配：**0**。
- README 旧引用：**0**。
- Python 旧 imports 和旧图件输出路径：**0**。
- README 审核数量：**10**。

机器可读结果：`model_validation/evidence/shared/tvsim_core_naming_audit_v1.json`。

## 复跑命令

```bash
.tools/tvsim-env/bin/python -m pytest -q
.tools/tvsim-env/bin/python -m model_validation.runners.shared.generate_evidence_manifest
```

全量回归结果：**632项收集，628通过、4跳过**。证据 manifest 已重建；不据此声明任何架构性能、硅测或签核结论。
