# P75 — Qwen3.5-9B Ramulator逐操作地址请求与TVSim回灌

日期：2026-12-02  
状态：两个完整DRAM flow已拆成192个真实32-B地址请求，经5通道LPDDR5完成并将逐op延迟回灌D12。

## 1. 配置与守恒

- 5个独立x16 LPDDR5-6400通道，峰值合计64 GB/s，与事件模型128 B/global-cycle一致。
- 请求**192个**，全部完成；队列重试**0次**。
- 地址为确定性的子集私有连续布局，按32-B cacheline轮转通道；不是最终tensor物理地址图。

| flow | 类型 | requests | baseline finish | Ramulator finish | extra |
|---|---|---:|---:|---:|---:|
| f00000000 | dram_read | 128 | 32 | 69 | 37 |
| f00006046 | dram_write | 64 | 6508057 | 6508082 | 25 |

## 2. TVSim回灌与边界

- D12 makespan：**71,940,033 → 71,940,070 cycles**，变化**+37 cycles（+0.000051%）**。
- 仅两个操作收到外部完成延迟；DRAM/NoC bytes和操作数保持不变。
- 这是两个flow的一次性回灌，不是完整权重/state/KV流量，也未与BookSim2同时迭代。

- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_ramulator_flow_feedback/qwen35_ramulator_flow_feedback_v1.json`
- 请求：`model_validation/evidence/tvsim2_qwen35/qwen35_ramulator_flow_feedback/artifacts/d12_dram_requests.jsonl`
- 完成：`model_validation/evidence/tvsim2_qwen35/qwen35_ramulator_flow_feedback/artifacts/d12_dram_completions.jsonl`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_ramulator_flow_feedback
python -m pytest -q simulator_tests/tvsim2_qwen35/unit/test_qwen35_ramulator_flow_feedback.py
```
