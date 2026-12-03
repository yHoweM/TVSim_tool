# P64 — Qwen3.5-9B第二权重Bank与双SA事件DSE

日期：2026-12-02  
状态：完成P1/P4/P8×SA1/SA2×1/2个权重bank的24点真实操作级事件扫描；4项单元测试覆盖映射、反压、流量、能量与面积。第二bank不改变当前主候选。

## 1. 目的与范围

P63在固定共享权重bank时只观察到约4%的Prefill双SA收益和近乎零的Decode收益。本轮回答：增加第二份物理权重bank是否能解除局部端口限制？

本轮是**机制级Prefill/Decode事件实验**，不是完整Lout、多请求QoS或全硬件空间全局最优证明。

## 2. 映射与物理合同

- Prefill full-H：FFN权重bank 64映射到单bank `(64,)`或双bank `(64,67)`；
- Decode：共享权重bank 48映射到 `(48,)`或 `(48,67)`；
- 操作按ID在两个bank间交替分配，保持地址映射确定；
- DRAM仍为共享128 B/cycle；每核NoC/DMA仍各256 B/cycle；leaf FIFO仍为32 KiB双槽；
- 第二bank新增一个64-KiB/1024-bit/1RW SRAM宏，面积和漏电均入账；
- 不增加第二份DRAM、NoC或DMA资源，不改变MAC和动作/字节计数。

## 3. 周期结果

| P核 | SA2加速（1 bank） | SA2加速（2 banks） | 第二bank加速（SA2） |
|---:|---:|---:|---:|
| P1 Prefill | 1.044709× | 1.045905× | 1.001251× |
| P4 Prefill | 1.044062× | 1.045239× | 1.001232× |
| P8 Prefill | 1.043167× | 1.044320× | 1.001207× |

Decode h=1024下，第二bank在P1/P4/P8的SA1和SA2中均为**1.000000×**。第二bank没有解除共享外部权重流、广播同步或其他局部资源的约束。

## 4. 能量、EDP和面积代价

以下比较均为同一P核数、SA=2时增加第二bank：

| 阶段 | P核 | 能量变化 | EDP变化 | P侧面积变化 |
|---|---:|---:|---:|---:|
| Prefill | P1 | +0.183934% | +0.058796% | 11.902265→11.924262 mm² |
| Prefill | P4 | +0.203794% | +0.080524% | 47.609062→47.697049 mm² |
| Prefill | P8 | +0.210891% | +0.090058% | 95.218124→95.394098 mm² |
| Decode | P1 | +0.466398% | +0.466398% | 11.902265→11.924262 mm² |
| Decode | P4 | +0.616124% | +0.616124% | 47.609062→47.697049 mm² |
| Decode | P8 | +0.666334% | +0.666334% | 95.218124→95.394098 mm² |

能量增加来自新增SRAM的静态漏电积分；动态动作能量逐点不变。面积只包含P核内容，不含D、NoC、DMA、PHY、控制器或P&R。

因此第二bank在当前账目中**同时增加面积和能量，却没有有意义的周期收益**，不进入当前主候选。双SA自身的能量/EDP结论仍受P63所列闲置功率缺项限制。

## 5. 验证与守恒

- 24个锚点均有独立checkpoint和完整事件/能量/面积分解；
- 同一阶段、同一P核数下，操作数、DRAM bytes、NoC bytes逐项一致；
- 单/双bank动态动作能量一致；
- 微测试证明：共享bank使两个操作串行，独立bank可消除局部串行；外部资源不因此复制流量；
- 默认配置保持P38–P63行为；Hybrid3D单元回归通过，证据未生成时仅跳过对应证据测试；
- 旧CACTI归档缺失时，物理校准从现有P46结果恢复同一64-KiB bank数值，不产生新的物理假设。

## 6. 实现与复现

- 调度：`model_validation/runners/tvsim2_qwen35/gdn_global_broadcast.py`
- 扫描：`model_validation/runners/tvsim2_qwen35/run_qwen35_weight_bank_dse.py`
- 面积：`model_validation/runners/tvsim2_qwen35/qwen35_pcore_physical.py`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_weight_bank_dse.py`
- 证据：`model_validation/evidence/tvsim2_qwen35/qwen35_weight_bank_dse/qwen35_weight_bank_dse_v1.json`
- 锚点：`model_validation/evidence/tvsim2_qwen35/qwen35_weight_bank_dse/anchors/`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_weight_bank_dse
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_weight_bank_dse.py -q
```

所有结果均为当前事件/物理proxy，不是硅测、P&R签核或未扫描空间的全局最优。
