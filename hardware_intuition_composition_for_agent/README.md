# Hardware Intuition Composition for Agent

本目录沉淀面向 AI 加速器研究的 agent 技能、项目语境和文献监测能力。核心主线是注意力机制的计算—存储联合优化，覆盖 LLM、多模态/DiT、SNN、2D/3D 存储架构、事件驱动模拟器以及 FPGA/ASIC 验证。

## 公开内容

- `specified_skill_accelerator/SKILL.md`：可复用的领域技能入口。
- `specified_skill_accelerator/references/`：研究背景、架构评审、项目模板和论文阅读地图。
- `specified_skill_accelerator/config/literature_monitor.json`：监测 venue、主题和检索参数。
- `specified_skill_accelerator/scripts/literature_monitor.py`：基于 OpenAlex 和 Crossref 的元数据检索脚本，仅使用 Python 标准库。

`src/` 是本地原始材料目录，不纳入公开快照。个人答辩材料、未公开稿件、工业资料和带再分发限制的论文只能按授权用于本地分析；公开输出应保留可公开的研究结论、引用链接和自行撰写的总结，不复制原始敏感内容。

## 作为本地 skill 使用

将 `specified_skill_accelerator/` 复制或链接到 agent 的技能目录，并保持其中的相对目录结构。例如：

```bash
mkdir -p ~/.agents/skills/hardware-intuition-composition
cp -R hardware_intuition_composition_for_agent/specified_skill_accelerator/. \
  ~/.agents/skills/hardware-intuition-composition/
```

技能的 `description` 用于触发领域任务；实际工作时仍需读取当前项目代码、配置和证据，不能只依赖研究背景摘要。

## 文献监测

手动运行：

```bash
python hardware_intuition_composition_for_agent/specified_skill_accelerator/scripts/literature_monitor.py \
  --days 7 \
  --output /tmp/hardware-literature.md
```

默认检索 DAC、ISSCC、ISCA、JSSC，并扩展到 MICRO、HPCA、ASPLOS、ICCAD、TCAD 和 JSA。脚本执行公开元数据检索、venue 匹配、DOI/标题去重和候选排序，不下载论文全文，也不生成未经阅读的研究结论。

仓库根目录的 `.github/workflows/hardware-literature-monitor.yml` 每周一 09:17（北京时间）运行检索，并创建候选文献 GitHub Issue。也支持在 Actions 页面手动触发。候选文献需要后续 agent 或研究者进行摘要/全文精读、评分和研究关联分析。
