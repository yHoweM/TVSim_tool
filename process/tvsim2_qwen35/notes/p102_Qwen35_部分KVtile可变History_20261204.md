# P102 — Qwen3.5-9B部分KV tile可变History

日期：2026-12-04  
状态：history=1025/1152的短请求1-token部分KV tile已完成真实D16事件与守恒验证。

## 1. 为什么需要这个实验

P100/P101只覆盖整128-token tile。真实continuous batching的history可以逐token变化，本轮验证短请求最后一个部分tile的一致缩放。

## 2. 配置与缩放合同

- 两个B8请求，有效B16；history=1025/1152。
- 短请求tile 8由max图中的128 tokens缩为1 token。
- KV bytes、QK/PV MAC和GEMM形状、D-tree/softmax duration及token相关端口流量同步缩放。
- 权重只读一次，私有MAC和DRAM逐项等于两个独立history贡献之和。

## 3. 结果

- cycles：**80,417,657**；相对两条G1串行加速：**1.780×**。
- 动态能耗降低：**38.61%**；DRAM降低：**44.61%**。
- 相对同history G2/max周期：**99.844%**。
- 部分tile操作计数：`{'kv_read': 512, 'decode_gqa_qk': 2048, 'decode_gqa_softmax': 2048, 'decode_gqa_pv': 4096}`。
- 短/长请求token审计：`{1: 3328}` / `{128: 3328}`；短请求QK/PV duration分别为11/15 cycles。

## 4. 结论边界与下一步

- 一个部分tile history对证明机制，不构成完整任意history成本映射。
- 下一优先级为P103：将可变history成本接入完整mixed服务，并明确插值或逐对锚点边界。

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_partial_history_group/qwen35_partial_history_group_v1.json`
- 完整事件：`model_validation/evidence/tvsim2_qwen35/qwen35_partial_history_group/g2_b16_h1025_h1152.json`

## 5. 复跑

```bash
.tools/tvsim-env/bin/python -m model_validation.runners.tvsim2_qwen35.run_qwen35_partial_history_group
.tools/tvsim-env/bin/python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_partial_history_group.py
```

## 6. 验证与推进日志

- 2026-12-04：完成history=1025/1152真实事件、部分tile形状/时长/端口流量审计及私有流量/MAC守恒。
- P102、P101、P100与P95定向回归共17项通过，退出码0。
- 最终TVSim2完整单元回归共428项：425通过、3个既有P94用例跳过、0失败，退出码0。P94仍未完成。下一优先级为P103可变history完整mixed服务重放。
