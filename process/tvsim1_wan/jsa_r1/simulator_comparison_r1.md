# 端到端模拟器对比实验（R1-M2：TVSim vs SCALE-Sim v2.0.2）

日期：2026-09-18
证据目录：`model_validation/evidence/tvsim1_wan/simulator_comparison/`（6 个 case JSON + summary.json + run.log + scalesim_trace_io_verification.json）
运行脚本：`model_validation/runners/tvsim1_wan/run_simulator_comparison.py`
对应论文位置：§4.4（`tab:simulator_comparison`，Table 5）；response letter R1-M2

## 为什么 JSA 需要这个实验

审稿人 R1 的 Major Comment 2 指出：原稿 §4 的对比全部是模块级校准（GEMM 对 SCALE-Sim、DRAM 对 Ramulator、SRAM 对 CACTI），EdgeDRNN 对比的是其自家解析模型；缺少在**目标负载**上与 SOTA 模拟器的端到端对比，且必须覆盖三个维度：(i) 预测 makespan 与流量，(ii) 仿真墙钟与内存占用，(iii) 事件量。Table 1 的功能矩阵不能替代实测。

设计：同一个 Wan2.1-1.3B block 的 GEMM 算子序列（14 个 GEMM 位点；按 head 展开成 58 个 SCALE-Sim 层，因为 SCALE-Sim v2 没有 batch 维度），双方各用单 64×64 OS 阵列 @ 1 GHz、层间串行、片上总量对齐（SCALE-Sim 三个操作数 buffer 合计 12970×3 KiB ≈ TVSim 38 MiB global SRAM）。SCALE-Sim 只支持 GEMM，因此两边都做 GEMM-only 投影：非 GEMM 算子（3×LayerNorm、2×softmax、2×vmul、2×vadd、1×GELU）移除后，其传递性 GEMM 祖先边保序接入。三腿：

1. `tvsim_single_core_tile_events`：完整 staging 链（LPDDR5 6.4 GB/s + HB-WMEM 100 GB/s → global SRAM → local SRAM → RF → PE），4 KiB 事务粒度，逐事务延迟 + Accepted/Retry 反压；
2. `scalesim_calc`：InterfaceBandwidth=CALC，stall-free 最佳情形下界；
3. `scalesim_user`：InterfaceBandwidth=USER，带宽取 TVSim 同尺度实测有效外部带宽 eff_bw = 总片外字节 / max(t_lpddr5, t_hbw)（T=1024 为 29.309 GB/s → 29 words/cycle）——即"把 TVSim 的带宽塞给 SCALE-Sim"的等带宽中间点。

## 结果（全部实测落盘，gates 全过）

健康检查：MAC 逐位一致（T=256：17,716,740,096；T=1024：53,955,526,656）；TVSim 事件数双通道交叉校验一致（events_processed == trace_records）；USER makespan ≥ CALC；trace 矩阵行数与 CSV 落盘行数一致。

### Makespan 三口径分解（T=1024）

| 腿 | makespan (cycles) | 说明 |
|---|---|---|
| SS-CALC | 14,519,366 | stall-free 纯计算包络，stall=0 |
| SS-USER | 29,826,633 | 仅加带宽一项：+15.3M stall（2.05×）；DRAM 读 317.2M→712.8M words（带宽不足时跨 fold 重取操作数） |
| TVSim | 616,982,379 | 再加两条 SCALE-Sim 不建模的契约：per-K-fold fill/drain 计价（PE busy 39.1M cycles = CALC 包络的 2.69×，算子范围 K=128 的 1.5× 到 K=8960 的 2.9×）+ 完整 staging 链暴露（PE busy 仅占 makespan 的 6.3%） |

口径重合处（§4.1 单遍 GEMM、同 fill/drain 约定）双方误差 <0.4%——端到端差距是建模范围之差，不是实现错误。

### 保真度的实现成本

| 腿 | T=256 wall / RSS / 事件量 | T=1024 wall / RSS / 事件量 |
|---|---|---|
| TVSim | 1312 s / 32 MiB / 180.3M events | 3767 s / 32 MiB / 542.0M events |
| SS-CALC | 1343 s / 5.9 GiB / 22.0M rows | 5213 s / 22.4 GiB / 63.6M rows |
| SS-USER | 1079 s / 7.7 GiB / 18.7M rows | 7265 s / 26.5 GiB / 69.6M rows |

T=1024：TVSim 多处理 8.5× 事件，RSS 反而低 715×/846×，墙钟低 1.4×/1.9×。SCALE-Sim 的矩阵物化设计随 token 增长（每 4× token，RSS ×3.8~3.9），线性外推到生产 T=8190 ≈ 180–210 GiB RSS、12–16 h/腿——未实测更大规模的直接证据，也是正文生产研究走 hierarchical 后端（§3.3.1，512–4096 token 计数器精确一致）的工程动机。

## 结论说明了什么

1. **对审稿人**：三个维度全部以冻结证据回答，范围限定（GEMM-only、单核、单 block、dtype 口径差异、residency 策略差异）全部写入正文与 run_contract，避免被读成吞吐量竞赛。
2. **对论文主线**：SCALE-Sim 在生产尺度单 block 即需 ~200 GiB 级内存，从实现成本上论证了 TVSim 流式事件内核 + hierarchical 后端的必要性；makespan 三口径分解同时演示了 TVSim 能暴露、而 SCALE-Sim 结构上无法表达的 staging/反压效应。
3. **对验证链**：MAC 逐位一致把两个工具钉在同一份算术负载上，§4.1 的 <0.4% 模块 parity 与 §4.4 的端到端对比形成"同口径一致、异口径可分解"的完整证据链。

## 注意事项

- SCALE-Sim 的 dram_read 在 USER 模式显著增大（带宽不足时跨 fold 重取），CALC 是取一次的理想口径——引用流量数字必须带模式。
- TVSim 侧 cluster weight buffer 在本实验禁用：1 MiB 池在 4 KiB 事务粒度下装不下五个并发第一波投影所需的对齐区域（会导致 streaming residency 池死锁），权重改走 global SRAM，与 SCALE-Sim filter scratchpad 同角色——已写入 run_contract.known_divergences，属 TVSim 调度限制而非 SCALE-Sim 优势。
- 编排器进程（旧内存代码）把 final tokens 选成 256 收尾；summary.json 已用 `summarize` 子命令重建，headline = T=1024。runner 中 `MAX_COMPARISON_TOKENS=1024` 保险丝防止误启动更大规模子进程。
- 复跑：`python model_validation/runners/tvsim1_wan/run_simulator_comparison.py run --probe-tokens 256 1024 --budget-s 9000 --outdir model_validation/evidence/tvsim1_wan/simulator_comparison`（总墙钟约 5.5 h；USER T=1024 单腿 7265 s / 27.8 GB RSS）。
