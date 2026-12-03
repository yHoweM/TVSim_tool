# 扩散机制消融实验（R1-M1：static graph / naive cache / branch-local W/H/M）

日期：2026-09-18
证据目录：`model_validation/evidence/tvsim1_wan/diffusion_ablation/`（12 个 JSON + run.log + summary.json）
运行脚本：`experiments/paper_runs/run_diffusion_ablation.py`
对应论文位置：§4.3（`tab:diffusion_ablation`，Table 4）、摘要；response letter R1-M1

## 为什么 JSA 需要这个实验

审稿人 R1 的 Major Comment 1 指出：论文声称 VR + 分支局部 Cache-DiT 版本化是核心机制，但没有实验量化"如果没有这套机制会错多少"。具体两点：

- (a) 论文说全局共享 cache flag 会引入跨 CFG 分支的 stale state，但没有实验展示 naive 模型在 makespan/流量/能耗上会产生什么错误；
- (b) 没有 W/H/M 感知求值与静态图求值的对比——如果差异大，这本身就是论文最强的动机性结果。

因此设计三路消融：**同一个冻结的生产契约**（hierarchical 后端 + operator-envelope 内存时序，50 步 W/H/M、双 CFG 分支），只切换求值模型：

1. `static`：50 步全部按满算执行、无 Cache-DiT 状态流量（等价于静态 DAG 求值器的报告口径）；
2. `naive`：保留 W/H/M 调度，但两条 CFG 分支共享一个全局 cache 槽位和一份物理分配；
3. `tvsim`：正确的分支局部版本化（论文正式口径）。

矩阵 = 3 模型 × {1.3B, 14B} × {2D, 3D} = 12 腿。两个消融开关实现在 `tvsim/dispatch/dispatcher.py`（`WanExecutionConfig.static_full_compute` / `naive_global_cache`，互斥校验），naive 模式额外统计跨分支 stale 绑定次数。

## 结果（全部实测落盘）

### Static graph vs W/H/M replay

| 配置 | static makespan | W/H/M makespan | 高估倍数 |
|---|---|---|---|
| 1.3B / 2D | 1254.759 s | 387.301 s | 3.24× |
| 1.3B / 3D | 1151.341 s | 355.030 s | 3.24× |
| 14B / 2D | 23080.333 s | 6885.555 s | 3.35× |
| 14B / 3D | 22213.374 s | 6624.992 s | 3.35× |

MAC 与流量同因子：1.3B MAC 1.700×10¹⁵ vs 5.259×10¹⁴（3.23×），总流量 9145.7 GB vs 2837.5 GB（3.22×）。机制解释：50 步中每分支只有 13 步满算（W/M），static 无法表达被跳过的 37 步 H。
14B/2D 与 14B/3D 的 tvsim 腿 makespan（6885.555 s / 6624.992 s）与论文已发表数字**逐位一致**，复现性闭环。

### Naive cache vs branch-local

- makespan、MACs、分空间流量与正确版本**逐位相同**——错误完全无声；
- 但每次 replay 有 37/74 次 HIT（50%）绑定到对方 CFG 分支提交的 cache 张量，共 111 次 stale tensor load：1.3B 合 2.79 GB、14B 合 37.2 GB 的错误状态读取（每张量 = T×hidden×2 B：1.3B 为 8190×1536×2=25.16 MB，14B 为 32760×5120×2=335.50 MB）；
- cache 占用少报 2×：1.3B 151→75.5 MB，14B 2.01→1.01 GB，直接污染 §5 DSE 的容量分析输入。

## 结论说明了什么

1. **静态图求值对这类负载不是保守近似，而是 >3× 的结构性误估**——这直接支撑了论文"VR 必须把 diffusion-step 控制流和版本化 cache 状态显式化"的核心主张，已写入摘要（橙色高亮）。
2. **naive 共享 cache 的错误在所有上报指标中无任何签名**，只有功能层面的静默错绑——证明分支局部版本化是正确性要求而非优化 refinement。
3. 对审稿人的回信口径：这两点把 TVSim 的扩散专属机制从"设计描述"升级为"量化证据"，且全部在冻结生产契约下测得，与正文其他数字完全同源。

## 注意事项

- 首次回填时 1.3B stale 字节数曾误写为 11.2 GB、footprint 误写为 604→302 MB（错误地用了 14B 的 T=32760；32760/8190 恰好 4×）。已按 run_contract 实测参数（1.3B T=8190）修正为 2.79 GB 与 151→75.5 MB，tex 与 response letter 同步改完。
- 复跑命令：`python experiments/paper_runs/run_diffusion_ablation.py`（12 腿总墙钟约 5.1 h，峰值 RSS ~2.5 GB）。
