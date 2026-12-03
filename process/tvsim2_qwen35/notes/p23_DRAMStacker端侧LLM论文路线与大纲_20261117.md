# P23 — DRAMStacker端侧LLM架构论文推进路线与大纲

日期：2026-11-17

## 1. 论文定位

### 暂定投稿方向

- **主目标：HPCA**，以存储层次、3D DRAM带宽、端侧LLM性能/能耗和体系结构联合设计为主线。
- **冲刺目标：ISCA**，前提是形成清晰、可推广的架构机制，并完成可信的端到端性能、能耗、面积和热评估。
- 若核心贡献集中在P/D微架构与算子数据流，可考虑MICRO；若核心贡献转向编译器、运行时和Prefill/Decode服务调度，可考虑ASPLOS。
- 投稿窗口、当年主题和篇幅要求在架构冻结后再按官方CFP核对；本文件不锁定具体投稿年份。

### 工作题目（暂定）

**面向混合GDN/GQA端侧大语言模型的3D DRAM—计算—SRAM联合架构**

题目和摘要应由最终实验结果反推，暂不预设任何加速或能效数字。

### 核心研究假设

Qwen3.5-9B一类混合GDN/GQA模型在Prefill和Decode阶段呈现不同的计算形态、状态流量与阵列利用率。若将3D DRAM容量/带宽、P/D计算资源和分阶段SRAM数据流联合设计，可在16 GiB及端侧面积、功耗和散热约束下，改善端到端TTFT、TPOT、吞吐或每token能耗。

论文必须证明联合设计机制的收益来自哪里：垂直带宽、P/D分离、权重复用、SRAM驻留/流式策略，或调度策略。单独增加DRAM带宽或罗列一个核心配置不足以构成核心贡献。

## 2. 与已接收TVSim论文的边界

- TVSim/JSA论文的核心是面向扩散Transformer推理的事件驱动模拟器及其验证。
- DRAMStacker论文的核心应是端侧LLM的3D DRAM体系结构、流式数据流、资源配置和经校准的端到端评估。
- 若复用TVSim的事件内核或已发表的验证方法，应明确引用；新论文要说明LLM算子、Prefill/Decode、DRAM接口及P/D模型新增了什么。
- 不复用已发表论文的图表、表述或贡献声明；区分“模拟器能力”和“被评估架构的贡献”。

## 3. 投稿前的首要决策：冻结架构口径

当前记录中存在两组不能混算的配置：

| 记录 | Prefill计算映射 | Decode | 用途/状态 |
|---|---|---|---|
| P15/P16 | 12P，三个P核协同处理两个batch | 4D候选，职责待定 | 当前12P+4D候选及全局流式草案 |
| P17–P22 | 8P，每核一个batch | P21/P22中D核gated | 精细算子tiling及Tier-0/Tier-1 Prefill模型 |

投稿主架构不能把两种映射的每核SRAM、延迟、流量和面积数字拼在一起。第一阶段应以面积、通道、容量和精度约束固定对照矩阵，比较至少一个同构基线与一个异构P/D候选；完成筛选后选定唯一主架构。P21/P22的8P结果可继续作为模型校准和数据流基线，但是否成为最终芯片配置由联合DSE决定。

同时冻结并写入配置表：DRAM die数量/容量、buffer/base die拓扑、垂直接口和每channel持续带宽、MC/NoC、P/D核心数与算力、SP/SD、时钟、精度、风冷边界、模型版本和工作负载。未由物理或实测数据支持的值须标成假设或敏感性参数。

## 4. 论文正文大纲

### 1. Introduction

1. 端侧9B级LLM受模型容量、带宽、能耗和散热共同限制。
2. 混合GDN/GQA使Prefill与Decode的计算和状态访问不再能用单一GEMM/GEMV模型概括。
3. 现有问题：高带宽DRAM、阵列组织、SRAM驻留和P/D资源往往分开设计，端到端收益不清楚。
4. 提出研究问题、核心机制、适用范围和定量贡献；所有数字由后续完整实验填入。

### 2. Workload Characterization and Motivation

1. 描述Qwen3.5-9B文本骨干的GDN、Full-GQA、FFN、Norm、LM Head和状态/KV形状。
2. 逐阶段拆分Prefill与Decode的MAC、权重、激活、GDN状态、KV、临时工作区和访问复用。
3. 主工作负载沿用B=1/2/4/8、Lin/Lout=256/512/1024；至少包含B=8、Lin=1024的细粒度轨迹。
4. 解释为什么视觉和MTP暂不纳入首篇论文，并明确FP8精度/准确率证据边界。
5. 给出面积匹配的2D内存/同构计算基线，说明端侧约束与比较口径。

### 3. DRAMStacker Architecture

1. 展示DRAM die、buffer/base die（若采用）、logic die、混合键合/TSV、MC、NoC、P核、D核和本地SRAM的完整拓扑。
2. 说明buffer die的选型：若直接接口足够，则把同等PHY/队列/控制功能计入logic die；若加入独立die，则单列面积、延迟、能耗、带宽和热影响。
3. 定义Prefill和Decode的资源分工、共享DRAM channel策略、请求仲裁和空闲核心gating。
4. 明确容量与带宽的物理组织：die容量、channel地址映射、每channel带宽、持续效率、刷新和读写切换。
5. 给出P/D SRAM bank、端口、FIFO及数据交换契约；标出尚未进行RTL/P&R的部分。

### 4. Phase-Aware Streaming Dataflow

1. Prefill GDN：按K组/head-group处理，说明FP32状态池、Q/K/V/Z、Y收集、Out投影、权重K-slice和chunk顺序依赖。
2. Prefill Full-GQA：按KV group/Q head流式处理，说明因果KV tile、online softmax、Oacc、KV驻留和写回。
3. FFN：比较H逐tile/Downacc与完整H驻留；量化两种方案的容量、SRAM读写、周期和能耗。
4. Decode：明确权重跨batch复用映射、GDN状态读改写、KV读取、低M阵列利用率，以及D核承担的算子。
5. 连续请求/混合服务：说明Prefill与Decode并发时的带宽保障、动态借用、公平性和尾延迟。
6. 给出每阶段live-buffer图和逐核SRAM峰值；区分总容量、端口带宽、bank冲突和NoC流量。

### 5. Modeling and Validation Methodology

1. 计算模型：MAC/cycle、阵列fill/drain、利用率、依赖和算子调度。
2. GDN模型：blocked triangular solve、vector/SFU、状态精度转换及跨chunk顺序。
3. SRAM/NoC模型：bank读写服务、端口冲突、FIFO、路由、广播、反压和动态能耗。
4. DRAM模型：通道/Bank/Row、命令时序、刷新、读写翻转、持续效率、队列及垂直接口服务时间。
5. 能耗模型：SA、vector/SFU、SRAM动态与漏电、NoC、DRAM、控制及P/D gating；用实际运行时间积分漏电。
6. 校准与验证：模块级微基准、已知矩阵/内存流量、宏事件对照和端到端守恒检查；报告误差和抽象边界。
7. Tier-0/Tier-1只作为阶段性筛选；论文主结果须基于包含关键依赖、内存反压和动态访问能耗的最终事件模型。

### 6. Experimental Setup

1. 固定模型、精度、batch、输入/输出长度、并发请求和停止条件。
2. 主要比较：同容量2D内存与3D DRAM；同面积同构与P/D异构；无SRAM优化与完整H/分块流式。
3. 关键扫描：SP/SD、DRAM持续带宽、P/D算力、channel映射、权重跨batch复用率、buffer die开关、工作负载长度。
4. 指标：TTFT、TPOT、吞吐、每token/每请求能耗、总能量、EDP、SA利用率、SRAM/DRAM/NoC流量、面积和最高温度。
5. 公平性：保持模型精度、容量、逻辑面积或功耗预算一致；将峰值带宽和持续带宽分别报告。

### 7. Results

1. 端到端Prefill和Decode性能/能耗，覆盖B和上下文长度。
2. 3D DRAM相对面积匹配基线的收益分解：带宽、能耗、核心利用率和容量约束。
3. P/D异构化收益与代价：D核利用率、P核gating、共享带宽竞争和混合服务尾延迟。
4. SRAM DSE：容量高水位、bank冲突、H方案、权重/激活/状态复用及漏电交叉点。
5. 3D堆叠物理敏感性：buffer die、垂直接口、MC/NoC面积、DRAM效率和风冷温度。
6. 消融与敏感性：逐个关闭机制，避免把带宽、核心数和SRAM变化混为一个总收益。

### 8. Related Work / 9. Discussion and Limitations / 10. Conclusion

比较3D堆叠存储、near-memory processing、LLM Prefill/Decode加速、异构计算核心和混合线性注意力加速器。讨论FP8准确率、模型范围、物理实现、热约束、未支持算子及系统集成限制；结论只覆盖实验支持的场景。

## 5. 图表规划

- **Fig. 1**：问题与核心观察——混合GDN/GQA下Prefill/Decode瓶颈变化。
- **Fig. 2**：DRAMStacker堆叠拓扑和数据通路，明确buffer/base die位置或其省略理由。
- **Fig. 3**：GDN、Full-GQA、FFN的流式tile及SRAM生命周期。
- **Fig. 4**：P/D执行时序、共享channel仲裁和混合请求场景。
- **Fig. 5**：端到端TTFT/TPOT/吞吐/能耗对照及阶段分解。
- **Fig. 6**：SRAM容量、数据流和DRAM流量/能耗Pareto。
- **Fig. 7**：面积、功耗、温度、带宽效率与物理敏感性。
- **Table 1**：工作负载与精度；**Table 2**：架构配置；**Table 3**：模型/能耗/DRAM参数及证据来源。

## 6. 当前证据基线与缺口

### 已有进展

- P21 Tier-0：8P、B=8、Lin=1024的理想MAC占用为0.881746 s；只包含MAC、DRAM访问能量和P-SRAM漏电敏感性，不能当成完整TTFT或总能耗。
- P22 Tier-1：加入SA fill/drain、online softmax proxy和FFN SiLU后为0.958914 s，较Tier-0高约8.76%；完整H方案相较短K Downacc方案为1.354260 s，说明调度和fill/drain值得建模。
- P21/P22使用8P基线；P15/P16另有12P+4D候选，需统一配置后才能将结果用于主论文。

### 投稿前必须补齐

1. GDN triangular solve、vector/SFU和状态读写依赖。
2. DRAM有效带宽、请求队列、读写转向/刷新、SRAM bank冲突和NoC反压。
3. SRAM/NoC动态能耗、不同bank电源状态及真实运行时间下的漏电。
4. 完整Decode和Prefill/Decode混合服务；尤其是跨batch权重复用和D核数据路径。
5. 16 GiB容量闭合、buffer die/直接键合选择、logic die面积与风冷热模型。
6. 至少一个有代表性的FP8模型准确率/质量依据，以及与强基线的公平对照。

## 7. 分阶段推进计划

### Gate 0：锁定研究对象

- 决定主架构候选和面积预算；明确8P或12P Prefill、D核数量/职责，不混用每核结果。
- 固定DRAM stack拓扑、容量、channel和buffer/base die选项。
- 固定模型、量化策略、batch/上下文/输出长度和论文主问题。

### Gate 1：闭合数据流与容量

- 为GDN、Full-GQA、FFN、Norm、LM Head和Decode逐算子给出shape、tile、生命周期、每bank读写和DRAM bytes。
- 检查K-slice双缓冲的持续供数条件、每核SRAM物理bank和端口；把逻辑高水位与物理容量分开。
- 用同一核心配置重算Prefill与Decode的容量和流量。

### Gate 2：从Tier-1推进到可审计事件模型

- 加入GDN solve与vector/SFU周期；保持可追踪事件依赖。
- 接入SRAM/NoC服务、回压和有效DRAM时序；禁止用宏观总bytes直接代替makespan。
- 输出逐阶段timeline、资源占用、stall原因和流量守恒报告。

### Gate 3：实现Decode及联合调度

- 建立B=1/2/4/8下的GEMV/GDN/KV映射，分离权重读取一次与跨请求复用。
- 对比同构P执行、P/D分离、不同D核规模和共享带宽策略。
- 单独跑Prefill、单独跑Decode，再跑混合请求及尾延迟。

### Gate 4：校准、能耗和物理筛选

- 校准DRAM持续效率、SRAM访问能耗、NoC能耗和MAC/SFU能耗。
- 更新面积、MC/PHY、HB接口、buffer die（若有）及风冷温度。
- 按面积或功耗预算进行消融和Pareto筛选，不按单一峰值带宽挑配置。

### Gate 5：成稿与投稿门槛

- 每个主结论至少有一项直接测量/校准证据、一项消融和一项敏感性分析。
- 结果可由脚本复现；配置、模型、结果JSON和图表来源可追溯。
- 所有摘要数字来自最终事件模型；理想下界和代理能耗仅作下界/敏感性说明。
- 冻结正文后核对HPCA/ISCA/MICRO官方CFP、匿名要求和重复投稿政策。

## 8. 最近的执行顺序

1. 先解决8P与12P+4D的架构版本分歧，并建立面积/内存约束一致的候选表。
2. 在当前Tier-1代码上补GDN solve、vector/SFU、SRAM/NoC反压和DRAM service time，明确每项事件的单位与依赖。
3. 复核Prefill权重读取是否按8个M宏块重复、是否可跨P核广播或跨宏块复用；把该选择作为数据流DSE，而非固定假设。
4. 完成Decode与P/D核心评估，再做Prefill/Decode混合服务。
5. 最后联合SRAM/DRAM能耗、面积与热敏感性，确定文章贡献和最终图表。

**阶段性判断：**P21/P22已把Prefill从容量表推进到可执行的宏事件模型，足以支撑模型开发和筛选；离HPCA/ISCA级论文证据还差冻结架构、完整Decode、内存/NoC回压、动态能耗、强基线和物理可行性闭环。

## 9. P24/P25研究更新（2026-11-17）

- P21/P22的0.881746/0.958914 s保留为历史结果；按固定版本Transformers Qwen3.5参考fallback的c=64重算六项GDN主GEMM后，P24部分Tier-1时间为0.972923 s。三角求解、FP32运算、内存服务和反压仍未闭合。
- P25给出的GDN求解工作量为6.342G MAC/P核/Prefill。256个假设FP32 MAC lanes/cycle下，完全串行求解约52.6 ms；仅与六项recurrent GEMM做资源重叠时约增加10.5 ms。两种时间都是部分路径敏感性情景，不是TTFT结果。
- P25按单V-head/chunk复用临时buffer，得到337 KiB scratch、3601 KiB/core逻辑高水位候选。该点未包含跨head重叠所需的额外buffer与bank/端口成本；4 MiB仍是待物理审计候选。
- P26利用一个K/Q head服务两个V head的结构，共享原始QKᵀ；每P核每128-token宏块可省16.78M MAC和8,128个SA proxy cycles。一个head-pair预取scratch上界为529 KiB；按64 KiB bank容量和独立权重ping-pong估算，4 MiB候选只剩1个bank，FIFO/NoC缓冲需纳入同一DSE。
- 下一顺序调整为：先冻结目标kernel与FP32/低精度路径，再确定solver lane和行依赖延迟；随后联合扫跨head buffer/SA-vector重叠及SRAM bank。之后再把事件接入DRAM/NoC服务模型，并继续原计划的Decode与P/D DSE。
- 详细证据见[P24](p24_Qwen35_GDN_chunk64语义与Tier1重基线_20261117.md)和[P25](p25_Qwen35_GDN三角求解映射与SRAM重核_20261117.md)。

P26详情：[Qwen3.5 GDN V-head pair重叠与SRAM余量DSE](p26_Qwen35_GDN_Vheadpair重叠与SRAM余量DSE_20261117.md)。
