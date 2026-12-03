# 文献监测与精读流程

## 目标

持续跟踪 LLM、多模态/DiT、SNN 加速器，2D/3D 存储与 PNM/CIM/HBF，热感知架构，以及性能/能耗/事件驱动模拟器。核心 venue 为 DAC、ISSCC、ISCA、JSSC，扩展 venue 为 MICRO、HPCA、ASPLOS、ICCAD、TCAD 和 JSA。配置见 `../config/literature_monitor.json`。

## 两层流程

### 自动候选检索

`../scripts/literature_monitor.py` 使用 Python 标准库访问 OpenAlex 和 Crossref：

1. 按主题查询给定时间窗口内的公开元数据。
2. 用 venue 全名/缩写进行本地匹配，避免把搜索词命中当作真实 venue 证明。
3. 按 DOI 和规范化标题去重，合并来源。
4. 按主题命中、标题相关性和 venue 产生检索优先级；该优先级不是论文质量评分。
5. 输出 Markdown 候选清单，标注是否仅检索到摘要/元数据及 API 警告。

脚本不下载全文、不绕过付费墙、不调用生成式摘要，也不把候选自动写成研究结论。

### Agent/研究者精读

对高相关候选执行：

1. 通过 DOI、出版社、作者主页、arXiv 或合法机构访问获取摘要/全文。
2. 标记阅读深度，核验 venue、年份、作者、DOI 和正式发表状态。
3. 使用六维评分：主题匹配 35、方法/证据 20、新颖性 15、来源质量 10、当前项目价值 10、归档价值 10。
4. 提取 workload、硬件、memory/dataflow、基线、验证层级、关键数值、局限及与 TVSim/3D/SNN 的关系。
5. 需要进入长期知识库时另行确认；自动流程不得直接修改 curated notes。

## 手动运行

从仓库根目录执行：

```bash
python hardware_intuition_composition_for_agent/specified_skill_accelerator/scripts/literature_monitor.py \
  --days 7 \
  --output /tmp/hardware-literature.md
```

调试单个来源：

```bash
python hardware_intuition_composition_for_agent/specified_skill_accelerator/scripts/literature_monitor.py \
  --sources openalex \
  --days 30 \
  --max-candidates 10
```

参数：

- `--end-date YYYY-MM-DD`：固定检索结束日，便于重放。
- `--sources openalex,crossref`：选择来源。
- `--max-candidates N`：限制输出候选数。
- `--config PATH`：使用另一份检索配置。

## 定期运行

仓库根目录 `.github/workflows/hardware-literature-monitor.yml`：

- 每周一 01:17 UTC，即北京时间 09:17。
- 在 GitHub-hosted runner 上使用标准 Python，无第三方包和私有 API key。
- 将结果创建为 `Hardware literature candidates | YYYY-MM-DD` Issue。
- 支持 `workflow_dispatch` 手动运行并设置 lookback days。
- GitHub 不保证 schedule 精确到分钟；Actions 用量和 API 限流仍可能导致延迟或失败。

该机制不依赖当前 agent 会话存活。若禁用 Issues 或 Actions，需要改为本地 cron/其他调度器，并单独配置输出位置。

## 可靠性与边界

- OpenAlex/Crossref 对新会议论文和 IEEE 元数据的收录存在延迟；一周无候选不代表该 venue 没有新工作。
- 会议正式论文集通常按会议批次上线，而非均匀逐篇出现；可在会议前后扩大至 30–60 天窗口手动补检。
- ISSCC/JSSC 等论文可能只有出版社元数据或摘要，必须明确阅读深度。
- 检索脚本只保留标题、venue、日期、DOI、URL 和主题命中，不保存作者邮箱或本地资料内容。
- 每月检查关键词和误报，每季度检查 venue alias、API 行为和重复候选。
