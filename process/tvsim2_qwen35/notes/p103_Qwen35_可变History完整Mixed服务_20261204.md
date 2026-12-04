# P103 — Qwen3.5-9B可变History完整Mixed服务

日期：2026-12-04  
状态：真实history=1024/1026 G2锚点已进入两个请求完整Lout256 mixed时间线；其余步骤回退G1。

## 1. 为什么需要这个实验

P100-P102只验证单步可变history权重共享，P98/P99完整服务又只允许同history合批。本轮闭合两者之间的接口缺口，但不外推任意history成本。

## 2. 配置与调度合同

- 两个共同到达的合成B8/Lin1024/Lout256请求，共4096个输出token。
- 第二个请求完成Prefill后，第一个请求正在执行不可抢占Decode；下一token边界自然形成history=1024/1026。
- 仅该精确history对使用新真实D16 G2事件，其余Decode采用P97 G1锚点插值。
- 每个事件记录逐成员history/token index；G2使用对应SRAM bank、面积和漏电，不免费获得组缓冲。

## 3. 真实G2锚点

- cycles：**80,289,055**；动态能耗：**0.169532 J**；DRAM：**9,838,329,856 bytes**。
- D-tree MAC利用率：**9.78%**；MAC和权重流守恒断言通过。

## 4. 完整服务结果

| 配置 | Decode事件 | 平均组大小 | 吞吐(token/s) | 平均TPOT(ms) | P phase利用率 | D phase利用率 | 能耗/token(J) |
|---|---:|---:|---:|---:|---:|---:|---:|
| g1 | 510 | 1.0000 | 53.247 | 288.924 | 5.38% | 97.31% | 0.060039684 |
| anchored_variable_g2 | 509 | 1.0020 | 53.334 | 288.432 | 5.39% | 97.30% | 0.060377217 |

可变history策略包含**1个G2和508个G1事件**，总Decode事件由510降为509。
相对G1：吞吐变化**0.163%**，平均TPOT变化**-0.170%**，能耗/token降低**-0.562%**。
G1与原调度器makespan差值为**0.0 cycles**，逐请求完成时刻等价：**True**。

## 5. 结论边界与下一步

- 一个精确history对和一个G2事件只证明完整服务接口可运行，不构成任意history成本映射或普遍QoS收益。
- 下一优先级为P104：评估覆盖连续history对所需的锚点/插值策略，再讨论多事件variable grouping。
- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/qwen35_variable_history_mixed_service_v1.json`
- 真实G2事件：`model_validation/evidence/tvsim2_qwen35/qwen35_variable_history_mixed_service/g2_b16_h1024_h1026.json`

## 6. 复跑

```bash
.tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_variable_history_mixed_service
.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_variable_history_mixed_service.py
```

## 7. 验证与推进日志

- 2026-12-04：完成1024/1026真实G2事件、两个请求完整Lout256服务、逐成员history/token守恒和G1原调度器等价验证。
- P103、P102、P98与P99定向回归共16项通过，退出码0。
- 最终TVSim2完整单元回归共432项：429通过、3个既有P94用例跳过、0失败，退出码0。P94仍未完成。下一优先级为P104连续history对锚点/插值误差边界。
