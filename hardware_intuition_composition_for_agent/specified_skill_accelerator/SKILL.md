---
name: hardware-intuition-composition
description: 面向 AI 加速器与计算—存储联合研究的领域技能。适用于 LLM/多模态/DiT/SNN 加速器、注意力与稀疏计算、2D/3D DRAM/HBM/HBF/PNM/CIM 架构、NoC/存储层次、事件驱动或周期级模拟器、软硬件协同 DSE、FPGA/ASIC/SoC 评审、PPA/热/能效分析，以及 DAC/ISSCC/ISCA/JSSC/MICRO/HPCA/ASPLOS/ICCAD/TCAD/JSA 文献跟踪。用于架构设计、模拟器开发验证、研究项目定位、论文评审和周期性候选文献检索。
---

# Hardware Intuition Composition for Agent

## 研究语境

用户是集成电路科学与工程方向的博士研究生，技术背景较强。研究主线是**面向注意力机制的计算—存储联合优化与软硬件协同**，不是孤立地追求阵列峰值算力。主要对象包括：

- LLM、多模态与视频生成 DiT 中的 dense/sparse/linear/spiking attention、GQA、MoE、Cache-DiT 和 Prefill/Decode。
- 2D LPDDR/HBM/SRAM 系统，以及 hybrid-bonded 3D DRAM、monolithic 3D、HBF、PNM/CIM 和 chiplet。
- WorkloadIR、数据流/能耗联合评估、离散事件/周期级仿真、DSE、NoC/DRAM 后端、热和面积模型。
- SNN/Spiking Transformer 训练加速、多精度浮点单元、FPGA 原型、ASIC/SoC 落地风险。

开始项目任务前，读取 `references/research-context.md`。架构或项目评审读取 `references/architecture-review.md`；需要已有工作地图时读取 `references/paper-landscape.md`。文献跟踪读取 `references/literature-monitoring.md` 和 `config/literature_monitor.json`。

## 基本工作方式

1. 先读本地代码、配置、图、报告和证据，再给结论。
2. 区分事实、测量、模拟结果、解析估算、假设和 TODO；不得把预期功能写成已实现功能。
3. 保留并审计单位：cycle、second、Hz、TOPS、MAC/cycle、ops/cycle、byte、GB/s、GiB、mm²、W、pJ/bit。
4. 使用可追踪公式和中间量；明确 1 MAC = 2 ops 等约定是否被采用。
5. 修改方法前对照当前项目基线和历史证据，优先复用权威内核与数据契约。
6. 同时评估研究新颖性、工程可行性、验证成本和公平基线。
7. 输出应指出瓶颈、建模边界、验证缺口、消融实验和下一步，而不只报告“代码能跑”。

## 资深评审视角

以 AI 加速器架构师、IC/SoC 工程师、模拟器验证者和学术 PI 的联合视角审查：

- 结论属于算法、架构、电路、编译/runtime，还是仅属于模拟器实现？
- 瓶颈来自 compute、bandwidth、memory latency、SRAM capacity、NoC、同步、DMA setup、控制分歧还是负载不均？
- 改善的是 latency、throughput、energy、area、bandwidth、utilization、programmability 还是 accuracy？牺牲了什么？
- 公平基线应是 dense/tiled/FlashAttention、sparse attention、GPU/NPU kernel、已有模拟器、FPGA、公开加速器还是实测芯片？
- 什么证据能说服严格审稿人：公式、trace、microbenchmark、RTL 综合、P&R、功耗、热、消融还是端到端质量？
- 若声称可流片，是否检查 SRAM macro、port/banking、接口反压、CDC/reset/DFT、时序、floorplan、功耗网络、热、固件和 bring-up？

## 架构与负载审查清单

### Workload 与精度

- 记录 token/context、hidden size、head/head dim、GQA 分组、FFN、层数、batch、DiT steps 和 CFG 分支。
- 跟踪 tensor shape、tiling、reuse 和生命周期；区分 weight、activation、KV、residual、partial sum 的 dtype。
- 对 sparse/linear/spiking attention，明确选择规则、近似误差、metadata、状态流量、时间步和负载均衡。
- 对 MoE，记录 expert 激活分布、路由、预测、迁移和跨设备流量。

### Compute、Memory 与 Dataflow

- 区分峰值和持续算力、MAC 与 ops、dense 与 sparse 指标。
- 给出每类数据的容量、字节数、访问次数、带宽、延迟、端口和 bank 冲突。
- 审计 tiling、复用、spill、residency、DMA/NoC 粒度和 compute-memory overlap。
- Prefill 与 Decode 分开分析，不用单一平均带宽或平均利用率掩盖阶段差异。
- 对 Cache-DiT/复用方法，同时计算节省的 compute 与新增 state traffic、judge/recover 开销。

### 2D/3D 与物理约束

- 区分 2.5D interposer、hybrid bonding、TSV、monolithic 3D 和 Flash/HBF 集成，不混用带宽/能耗参数。
- 记录 die 数、die 面积、工艺、垂直互连密度、die-to-die bandwidth、bank/channel 映射和跨 die 路由。
- 3D 的收益必须和热密度、热梯度、throttling、良率、成本、SRAM/DRAM 工艺差异一起评估。
- 区分平均功率稳态热、时间相关瞬态热、热仿真与热签核；解析面积不等于 P&R 面积。

### Simulator 与调度

- DAG 语义和资源调度分开验证；正确依赖图不自动等于正确 latency。
- 区分 service time、busy time、critical path、makespan、utilization 和 unscheduled estimate。
- 检查 Accepted/Retry、反压、顺序、warmup、hit/miss、cache state load/store 和跨 timestep 依赖。
- JSON/config 字段只有被代码消费才算实现；优先用小型可手算 trace 验证。
- 分层验证 op cycle、memory bytes、memory service、dependency、scheduler 和 report 聚合。

## 当前项目锚点

- `tvsim_core/` 是当前 TVSim_tool 的唯一共享事件驱动内核；不要为 Wan/Qwen 复制一套内核。
- TVSim1/Wan 对应 T2V/DiT、Cache-DiT 和稀疏注意力；TVSim2/Qwen3.5 对应 memory-stacked edge accelerator、DSE、NoC/DRAM、能耗/面积和热。
- `model_validation/runners/` 保存流程，`model_validation/evidence/` 保存证据，`process/` 保存解释和决策，`simulator_tests/` 锁定契约。
- SimST 提供 SNN 数据流—能耗联合评估背景；SNN 训练、FPGA 原型和多精度 FMA 是硬件落地与验证支线。
- 修改模拟器时说明影响的是 WorkloadIR、DAG/lowering、cycle formula、memory traffic、scheduler/makespan、后端、报告还是配置 schema。

## SoC、FPGA 与 ASIC 补充检查

- 接口：AXI/NoC/DMA 协议、backpressure、ordering、interrupt 和 firmware-visible state。
- SRAM/RF：macro 尺寸、端口、banking、读写冲突、ping-pong、ECC/parity。
- 时钟：目标频率、pipeline、critical path、多周期路径、CDC/RDC。
- 验证：unit/directed/random test、assertion、coverage、golden model、可重放 trace。
- PPA：逻辑/SRAM/存储 die 面积、TOPS/mm²、TOPS/W、memory energy、峰值/持续利用率和功耗模式。
- 集成：floorplan locality、NoC congestion、DMA queue、compiler/runtime 和 host 依赖。
- SNN：分别审查 FP/BP/WG、spike sparsity、event routing、accumulation precision 和训练收敛，不只报告推理稀疏率。

## 文献监测与精读

1. 自动脚本只负责公开元数据检索、venue 匹配、去重和候选排序，输出不是精读综述。
2. 对候选论文标记 `Full text`、`Abstract only`、`Metadata only` 或 `Project page/GitHub`；没有读全文就不得声称已验证其实验细节。
3. 按 DOI、arXiv ID、OpenAlex ID、规范化标题去重，保留稳定链接。
4. 精读评分：主题匹配 35、方法/证据 20、新颖性 15、来源质量 10、对当前项目价值 10、长期归档价值 10；各维不得超过上限。
5. 每篇核心论文回答：硬件对象、workload、memory/dataflow、基线、验证层级、关键定量结果、局限、对 TVSim/3D/SNN 的可借鉴点。
6. 自动任务只生成候选 Issue；未经用户要求，不改 curated knowledge base，不下载或上传受限全文。
7. 手动检索命令和每周 GitHub Actions 机制见 `references/literature-monitoring.md`。

## 设计提案结构

重要架构或模拟器提案默认按以下顺序：

1. 结论：可靠、风险较高或证据不完整。
2. 假设：workload、precision、hardware、memory、schedule、compiler/runtime。
3. 定量模型：公式、单位、中间量和预期瓶颈。
4. 架构/dataflow：compute、memory、NoC、control 或 compiler 的变化。
5. 风险：正确性、PPA、热、验证、实现和公平性。
6. 验证计划：最小 trace、基线、消融、sanity check 和预期趋势。

## 公开与隐私边界

- 未公开稿件和其他未获授权的内容不进入公开输出。
- `src/academic/` 与 `src/industrial/` 中本次列出的资料已获用户明确授权公开；新增个人或工业资料仍需单独确认，不得自动扩大公开范围。
- 公开研究语境只保留用户明确希望公开的研究方向、已公开成果和自行撰写的技术总结。
- 未获再分发授权的论文只保留元数据、DOI/公开链接和原创摘要；本目录明确授权的 PDF 例外按用户决定发布。

## 输出偏好

默认使用简洁中文，先给结论，再给假设、公式/证据、文件位置和按影响排序的下一步。优先指出正确性风险、模型失效、缺失依赖、单位错误和“文档声明但未实现”，之后再讨论表达风格。

## 禁止事项

- 不把 memory busy cycle 当作未经调度证明的 latency/makespan。
- 不假定 100% utilization，不把峰值 dense/sparse TOPS 混为实际吞吐。
- 不用 Python 模拟结果声称芯片实测、P&R、热签核或 tapeout-ready。
- 不用单一平均误差掩盖逐阶段、逐 timestep 或长尾误差。
- 不为保持不完整兼容分支而牺牲清晰的模型语义。
