
# JSA 二审调研笔记：相关模拟器文献核查（TransInferSim / ONNXim / PyTorchSim / SCALE-Sim v3）

调研日期：2026-10-12。用途：回复审稿人关于三个相关模拟器的讨论要求，以及"为何标定用 SCALE-Sim v2 而非 v3"。所有卷期页/DOI 均来自下列真实网页；未核实到的一律标"待核"。本仓库已有 R1 阶段对比实验记录 `process/tvsim1_wan/jsa_r1/simulator_comparison_r1.md`，可与本笔记互参。

## 1. TransInferSim（IEEE Access 2025）

**引用信息**（来自官方仓库 README 给出的引用块，与 IEEE Xplore 文档号 11202474 一致）：

> J. Klhufek, A. Marchisio, V. Mrazek, L. Sekanina, and M. Shafique, "TransInferSim: Toward Fast and Accurate Evaluation of Embedded Hardware Accelerators for Transformer Networks," *IEEE Access*, vol. 13, pp. 177215–177226, 2025, doi: 10.1109/ACCESS.2025.3621062.

- 作者单位：Brno University of Technology（Klhufek/Mrazek/Sekanina）+ NYU Abu Dhabi eBRAIN Lab（Marchisio/Shafique）。
- 来源：https://github.com/ehw-fit/TransInferSim （IEEE Access 为开放获取，DOI 页：https://ieeexplore.ieee.org/document/11202474 ）。

**核心建模契约**：
- **离散事件 + 周期级**：后续工作 TRAPTI（arXiv:2604.06955，同组作者）明确描述其为 "discrete-event, cycle-level simulation of Transformer inference on custom accelerators, enabling time-resolved analysis of on-chip memory occupancy"。
- **输入**：Transformer 负载的结构化描述（算子类型、张量维度、依赖关系）+ 加速器配置（一个或多个脉动阵列 + 片上 SRAM 层次 + 片外 DRAM）。
- **颗粒度**：算子级，支持 sub-tiling（`subops` 参数把大 GEMM 拆成可跨阵列调度的子算子）。
- **内存模型**：片上 SRAM 按张量生命周期跟踪 needed/obsolete 状态；容量不足时按可配策略（如 LRU）驱逐，needed 张量写回 DRAM 后再取回；DRAM 为容量/端口数/固定访问延迟模型（TRAPTI 实验中为 2 GiB、2 端口、80 ns），**不是命令级 DRAM 时序**（无 Ramulator 类集成）。
- **动态/数据相关负载**：不支持数据相关控制流/分支；但 KV cache 随解码步增长的**时间演化占用**可被跟踪（TRAPTI 用其做 SRAM banking/power-gating 探索）。
- **能耗面积**：集成 Accelergy（底层 CACTI，示例用 45 nm），报告 latency/energy/area。

**支持负载**：嵌入式 Transformer 推理，INT8 量化；已演示 GPT-2 XL（MHA）、DeepSeek-R1-Distill-Qwen-1.5B（GQA），序列长 2048。

**开源**：https://github.com/ehw-fit/TransInferSim ，MIT License，Python ≥3.9。

## 2. ONNXim（IEEE CAL 2024；审稿人所指的 "multi-core NPU simulator with Ramulator, supports LLM workloads"）

**引用信息**（官方仓库引用块 + IEEE Computer Society 页面双重确认）：

> H. Ham, W. Yang, Y. Shin, O. Woo, G. Heo, S. Lee, J. Park, and G. Kim, "ONNXim: A Fast, Cycle-Level Multi-Core NPU Simulator," *IEEE Computer Architecture Letters*, vol. 23, no. 2, pp. 219–222, Jul. 2024, doi: 10.1109/LCA.2024.3484648.

- 预印本：arXiv:2406.08051（2024-06-12）。POSTECH + KAIST（PSAL/CASYS 组）。

**核心建模契约**：
- **ONNX graph 输入**：是。作为 ONNX Runtime 的 execution provider 注册，复用其图优化（算子融合等）；也支持自定义格式的语言模型模式。
- **计算建模**：基于"片上 scratchpad 内的 tile 计算延迟确定"这一观察，**不逐拍模拟脉动阵列**，GEMM 延迟用闭式公式（l + width + height − 1）；ISA 为 Gemmini 扩展（MVIN/MVOUT、GEMM preload/GEMM、IM2COL、向量/激活指令）。核心模型对 Gemmini RTL 验证 MAE 0.23%。
- **Ramulator 集成**：是。片外 DRAM 用 Ramulator 周期级建模（DDR/HBM/LPDDR），NoC 用 Booksim2 或 simple 延迟-带宽模型；配置中 `dram_type` 可选 ramulator/simple。
- **"fast-xor 内存"**：**待核**。论文与仓库中未出现 "fast-xor" 字样；其实际机制是通道间负载均衡采用 IPOLY 散列（Rau 1991, pseudo-randomly interleaved memory）。审稿人若指地址散列，应表述为 IPOLY 而非 fast-xor。
- **迭代间变化的负载**：部分支持。论文明确支持动态输入形状（KV cache 随生成步增长）；GitHub 版增加 language mode：auto-regressive 生成阶段 + iteration-level batching + 请求 trace 文件。但无数据相关分支/跨 step 控制流路径状态。
- **多租户**：time-sharing / spatial-sharing 调度策略，可扩展。

**开源**：https://github.com/PSAL-POSTECH/ONNXim （Docker/手动构建均可）。当前算子覆盖：GEMM、Conv、Attention、GeLU、LayerNorm（README "Future Work" 节）。

## 3. PyTorchSim（MICRO 2025）

**引用信息**：

> W. Yang, Y. Shin, O. Woo, G. Park, H. Ham, J. Kang, J. Park, and G. Kim, "PyTorchSim: A Comprehensive, Fast, and Accurate NPU Simulation Framework," in *Proc. 58th IEEE/ACM Int. Symp. on Microarchitecture (MICRO '25)*, IEEE Computer Society, 2025, pp. 1363–1380, doi: 10.1145/3725843.3756045.

- 页码 1363–1380 来自 KAIST Pure 机构库条目（https://pure.kaist.ac.kr/en/publications/pytorchsim-...）；DOI 来自 ACM DL 条目页。ONNXim 同组（POSTECH+KAIST）。

**核心建模契约**：
- **PyTorch 前端**：是。基于 PyTorch 2 编译栈，自定义 Inductor 后端：FX graph → Aten IR / loop-level IR → MLIR（affine/linalg/memref/vector/vcix 等 dialect）→ LLVM → 扩展 RISC-V NPU ISA（VCIX 接口 + mvin/mvout/config DMA 指令 + ivpush/wvpush/vpop 数据流单元指令 + SFU）。用户只需把 device 指定为模拟 NPU。
- **NPU 后端**：标量/向量单元 + 可替换数据流单元（默认 weight-stationary 脉动阵列，经 VCIX 接向量寄存器堆），scratchpad + 共享 L2 SRAM，4D DMA（可隐式转置）。
- **仿真粒度**：双模式。ILS（指令级：扩展 Gem5 做时序 + 扩展 Spike 做功能）；TLS（tile 级：编译器生成 TOG——ONNX 格式的 DAG，节点类型 loopBegin/loopEnd/compute/loadDMA/storeDMA/waitDMA，compute 延迟离线取自 Gem5/Spike——TOGSim 在线执行，DRAM 用 **Ramulator 2**、互连用 Booksim 周期级建模）。
- **动态形状/控制流**：动态张量形状**当前不支持**——首次遇到新形状触发重编译（约 4% 开销），TOG 按 (model, batch) 缓存；数据相关向量操作假定用 masked 实现（延迟与数据无关）；稀疏算子的数据相关延迟通过 Spike 离线生成 per-tile 延迟文件支持；真正的运行时非确定性（如 RNG）TLS 无法建模；无跨 step 控制流路径状态。
- **特色**：支持训练（AOTAutograd）、多模型租户、chiplet 感知调度、稠密-稀疏异构 NPU（可挂 STONNE/Flexagon 核心）。对 TPUv3 验证 MAE 11.5%，比 Accel-Sim 快至 139×。

**开源**：https://github.com/PSAL-POSTECH/PyTorchSim （有 KSC 2025 / ISPASS 2026 教程分支）。

## 4. SCALE-Sim v3（ISPASS 2025）

**引用信息**（官方项目页 scalesim-project.github.io/publication.html 给出的 BibTeX）：

> R. Raj, S. Banerjee, N. Chandra, Z. Wan, J. Tong, A. Samajdhar, and T. Krishna, "SCALE-Sim v3: A modular cycle-accurate systolic accelerator simulator for end-to-end system analysis," in *2025 IEEE Int. Symp. on Performance Analysis of Systems and Software (ISPASS)*, Ghent, Belgium, 2025, pp. 186–200.

- **IEEE 正式 DOI：待核**（未检索到 10.1109/ISPASS… 条目；可用的永久标识为 arXiv:2504.15377，doi: 10.48550/arXiv.2504.15377）。注意官方页将第六作者拼为 "Samajdhar"，v2 论文中为 "Samajdar"（Ananda Samajdar），引用时建议沿用官方页拼法或核对论文首页。
- 发布时间：arXiv v1 2025-04-21（v2 2025-05-09）；项目页挂 Zenodo 记录 2025-04-07；ISPASS 2025 于 2025-05-11~13 在比利时根特举行。
- 仓库：https://github.com/scalesim-project/scale-sim-v3 。

**相对 v2 的五项增强**（摘要原文）：
1. 多核仿真：时空划分（spatio-temporal partitioning）+ 层次化内存结构；
2. 稀疏 SpMM：layer-wise 与 row-wise 稀疏（按 PyTorchSim Table 1 脚注，**不含非结构化稀疏**）；
3. **Ramulator 集成**：细致 DRAM 分析（v2 只有 InterfaceBandwidth=CALC/USER 的带宽折算）；
4. 精确数据布局建模，减少内存 stall；
5. **Accelergy 能耗/功率估计**。

**为何 TVSim 标定用 v2 而非 v3（供回复审稿人）**：
1. **标定目标匹配**：TVSim 需要逐拍对齐的是单阵列 GEMM 时序。本仓库 `experiments/scalesim_adapter.py` 即 "thin adapter to the installed SCALE-Sim 2.0.2 API"，`paper/figures/fig5_scalesim_parity/` 的 OS/WS GEMM 周期对齐与 R1 端到端对比（58 层 GEMM 序列、64×64 OS 阵列、MAC 数精确一致）均固定在 v2.0.2，版本可复现且社区验证历史长（v2 自 ISPASS 2020 起）。
2. **v3 的增量与 TVSim 自有机制重叠**：v3 新增的 Ramulator DRAM、Accelergy 能耗、多核划分，TVSim 已分别通过进程内 Ramulator2 桥（`tvsim/memory/ramulator.py`）、ERT/能耗链与自有事件引擎原生具备，换 v3 不增加标定保真度。
3. **输入契约不变**：v3 的负载输入仍是固定层序列的自定义格式（PyTorchSim Table 1 将其输入格式列为 Custom），同样无法表达 TVSim 需要的跨 step 控制流与 CFG 分支状态。
4. **重写风险**：v3 是 2025-04 的模块化重写，多核/层次内存路径改变了 stall 事件语义与 trace 格式；逐拍对齐所需的确定性单核矩阵展开路径以 v2 为基准更直接。

## 5. 能力打分矩阵

图例：✓ 支持 / partial 部分支持 / — 不支持。每条判断附一句依据。

| 维度 | TransInferSim | ONNXim | PyTorchSim | SCALE-Sim v3 |
|---|---|---|---|---|
| Tensor mapping & systolic timing | ✓ 脉动阵列+行/列 FIFO，sub-tiling 跨阵列调度，周期级 | ✓ WS 阵列闭式延迟公式+Gemmini 风格 tile 映射，对 RTL MAE 0.23% | ✓ VCIX 接口 SA+模板/Gemmini 式映射，对 TPUv3 MAE 11.5% | ✓ 核心即 SA mapping+逐拍 dataflow 时序 |
| 动态负载路径状态（CFG 分支/跨 step 控制流） | — 执行计划静态生成，仅 KV-cache 占用随时间演化 | partial 支持动态输入形状与 iteration-level batching，但无分支路径状态 | partial 有 per-tile 数据相关延迟，但动态形状需重编译、无跨 step 控制流 | — 输入为固定层序列 |
| Accepted-Retry 式反压 | — 容量不足走驱逐/写回，无请求级 accept/retry 契约 | partial 发射前检查 scratchpad/accumulator 可用（双缓冲），属隐式资源门控 | partial FIFO 满则 SA stall、vpop 阻塞等局部阻塞语义，非统一契约 | — DRAM stall 以统计量事后计入 |
| 片上+DMA 事件组合 | ✓ 离散事件同时覆盖计算与数据搬运，输出时间分辨占用 trace | ✓ 保留 tile 计算与 DMA 依赖，DRAM/NoC 周期级 | ✓ TOG 显式含 loadDMA/storeDMA/waitDMA/compute 节点 | ✓ 片上逐拍+内存接口事件 |
| DRAM 命令级时序 | — DRAM 为固定延迟+端口数模型 | ✓ 集成 Ramulator | ✓ 集成 Ramulator 2 | ✓ 集成 Ramulator（相对 v2 的新增项） |
| 3D 堆叠存储放置 | — 片上 SRAM banking 分析（TRAPTI），无 3D 堆叠 | — 无 | — 有 chiplet 感知调度但无 3D 堆叠存储放置 | — 层次化内存但无 3D 堆叠放置 |
| 能耗面积投影 | ✓ Accelergy+CACTI 报告 energy/area | — 论文未含能耗/面积模型 | — 正文未见能耗/面积模型（待核附录） | ✓ Accelergy 能耗/功率（面积经 Accelergy/CACTI） |

## 6. 对 TVSim 的差异点总结（供 rebuttal 引用）

依据本仓库手稿（`paper/manuscript_jsa_submit.tex` L74/L132–138）与实现（`tvsim/dispatch/cache_dit.py`、`tvsim/engine/`、`tvsim/memory/`）：

1. **Branch-local Cache-DiT 版本化 VR**：三者的负载图都是"一次编译/一次描述、整段执行"。TVSim 把不可变负载 VR 与动态执行状态分离，在 (step × CFG branch) 二维上维护版本化 Cache-DiT 状态（Fn/Mn/RMn 的 staging→commit 事务），并实现 judge-before-path 语义：前缀算子先执行、judge 后才实例化 HIT/MISS/FORCED_MISS 后缀路径（`tvsim/dispatch/cache_dit.py` 的 `PendingJudge`/`CacheDiTRuntime`）。TransInferSim 静态执行计划、ONNXim 动态形状但无分支、PyTorchSim 重编译缓存 TOG，均无此路径状态表达。
2. **Accepted/Retry 全资源统一反压**：ONNXim 的资源门控、PyTorchSim 的 FIFO 阻塞都是局部语义；TVSim 把 Accepted/Retry 契约统一施加于 PE、向量通道、片上 SRAM、DMA 与外部存储五类资源， stalled/retry 周期直接计入事件时间线，这是三者的对比表（手稿 Table 1）中仅 TVSim 打勾的能力。
3. **双内存空间 3D HBF 放置**：四者 DRAM 均为单一（命令级或固定延迟）空间；TVSim 支持双内存空间（如 LPDDR5 类近端 + HBM3/HBF 类 3D 堆叠权重存储）的架构级放置演示——35 GB 层可承载 Wan2.1-1.3B 与 14B 的驻留模型选择，`CacheTraffic` 记录携带 `memory_space` 字段，量化面积/流量放置/参数敏感性。
4. **层级化后端压缩**：R1 对比实验显示 SCALE-Sim 式矩阵物化足迹随 token 数线性膨胀（T=1024 已 22.4 GiB RSS，外推 T=8190 约 180–210 GiB / 12–16 h）；TVSim 的层级化 operator-envelope 路径在 512–4096 token 上与逐事件路径保持计数器精确一致（parity），使生产尺度（T≈8190、14B）研究可行，这是逐事件/逐拍工具（含上述三者）在 T2V DiT 尺度上的结构性缺口。
```
