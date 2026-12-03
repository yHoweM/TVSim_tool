# P52 — Qwen3.5-9B QoS约束下的Prefill优先与P借用门控

日期：2026-11-30  
状态：完成3种Lout混合、7种调度配置、21次完整有限trace调度；新增Prefill带宽优先和Lout≤512的P借用门控，新增5项回归测试。P50/P51默认公平DRAM行为保持兼容。

## 1. 当前硬件主候选与本轮问题

当前能效主候选仍为**8P+D8**：

- 8个P核，每核一个128×128 FP8 SA，500 MHz，合计131.072 TOPS；每P核67个64-KiB bank，即4.1875 MiB SRAM；
- 8个D核，每核16棵64-lane D-tree，共128棵，ASAP7验证7-cycle、II=1；
- D侧48个私有bank＋4个共享激活bank，共52 banks＝3,328 KiB＝3.25 MiB；
- D侧已审计面积3.181645 mm²，但不包含P核、NoC、DMA、PHY、控制器和P&R余量。

P49支持D8完整Lout能效/EDP优势，P50–P51却表明混合服务存在TTFT和尾TPOT问题。本轮不是重新做硬件DSE，而是在同一8P+D8上收束调度契约。

## 2. 显式QoS假设

采用以下合成QoS约束，数值不是用户SLA或生产要求：

```text
p95 TTFT <= 1.05 × 同trace P-only
p95 TPOT <= 1.10 × 同trace P-only
```

选择P51的`gap=4×Prefill cycles`到达间隔，分别运行short、mixed、long三种Lout组合。每个场景先得到P-only基线，再检查其他配置是否同时满足两个约束；在可行配置中分别选择最低能量/token、最高吞吐和最低p95 TPOT。

## 3. 新增调度机制

### 3.1 Prefill带宽优先

P50/P51默认所有活跃phase对128 B/cycle做max-min公平分配。P52新增`prefill_priority`：

1. Prefill先获得其独占事件对应的平均DRAM需求，保持standalone推进率；
2. 活跃Decode phase仅对剩余带宽做max-min分配；
3. 总分配仍不超过128 B/cycle，不创造额外带宽；
4. 已启动token不抢占，只改变并行期间的带宽分配。

该机制保护新请求TTFT，但可能拉长正在执行的Decode，因此必须联合检查TPOT。

### 3.2 Lout门控的P借用

`guarded`配置只允许Lout≤512的请求使用P Decode，Lout=1024仍由D Decode执行。其目的在于限制长输出请求的P/D轮转尾部，但它假设输出长度已知，不适用于未建模的EOS或自适应停止。

## 4. 对照配置

- `p_only_fair`：P-only基线；
- `fixed_fair` / `fixed_prefill`：固定PD，公平或Prefill优先DRAM；
- `borrow_fair` / `borrow_prefill`：不受限P借用，公平或Prefill优先DRAM；
- `guarded_fair` / `guarded_prefill`：Lout≤512才可借用P，公平或Prefill优先DRAM。

## 5. QoS可行域

| 配置 | short | mixed | long |
|---|---|---|---|
| P-only | 可行 | 可行 | 可行 |
| 固定PD＋公平DRAM | 不可行 | 不可行 | 不可行 |
| **固定PD＋Prefill优先** | **可行** | **可行** | **可行** |
| P借用＋公平DRAM | 不可行 | 不可行 | 不可行 |
| P借用＋Prefill优先 | 不可行 | 不可行 | 不可行 |
| 门控P借用＋公平DRAM | 不可行 | 不可行 | 不可行 |
| 门控P借用＋Prefill优先 | 不可行 | 不可行 | **可行** |

公平DRAM的固定PD在三个场景中p95 TTFT/P-only均为1.5792，超过1.05约束；P借用公平DRAM更达到1.7942。Prefill优先把固定PD和借用类的该比值降为0.9029或1.0470，但借用类的p95 TPOT恶化，仍无法满足1.10约束。

长输出时门控P借用退化为固定PD，因为所有请求Lout=1024均不能借用P，所以其指标与固定PD＋Prefill优先相同。short时门控不起作用；mixed时门控仍未把p95 TPOT压到约束内。

## 6. 可行配置中的能效与性能

固定PD＋Prefill优先相对同trace P-only：

| 场景 | 能量/token降低 | EDP降低 | 吞吐变化 | p95 TTFT变化 | p95 TPOT变化 |
|---|---:|---:|---:|---:|---:|
| short / gap4P | 35.722% | 34.884% | −1.288% | **−9.714%** | +1.639% |
| mixed / gap4P | 36.947% | 36.022% | −1.446% | **−9.714%** | +1.634% |
| long / gap4P | 37.575% | 36.609% | −1.525% | **−9.714%** | +1.627% |

三个场景中：

- **最低能量/token可行配置均为固定PD＋Prefill优先；**
- **最高吞吐可行配置均为P-only；**
- **最低p95 TPOT可行配置均为P-only。**

因此若研究目标是在上述QoS下最小化能量，当前调度候选可收束为**固定PD＋Prefill带宽优先**；若目标是最大化吞吐，则仍应保留P-only对照，不能宣称固定PD全面占优。

## 7. 为什么Prefill优先反而使P借用TPOT恶化

公平DRAM在Prefill与Decode之间折中分配，双方都比独占慢；Prefill优先让Prefill保持原速，Decode只能使用剩余带宽。P借用同时活跃P-Decode和D-Decode时，两条Decode路径分享剩余带宽，token间隔和轮转等待被放大：

- `short/gap4P`：P借用＋Prefill优先的p95 TPOT/P-only为1.3692；
- `mixed/gap4P`：门控P借用＋Prefill优先为1.4585；
- `long/gap4P`：P借用＋Prefill优先为1.4285。

这说明“保护Prefill”与“增加Decode引擎”不能独立叠加。当前QoS下，简单固定PD比双Decode路径更容易控制尾延迟。

## 8. 对当前架构判断的影响

1. **8P+D8仍是能效主候选，且调度候选进一步明确。**固定PD＋Prefill优先在三种负载均满足给定QoS，同时降低约35.7%–37.6%能量/token。
2. **不能把它写成全局最优硬件。**P52没有扫描其他P/D核数、SA、SRAM或DRAM配置，也没有真实生产trace。
3. **P-only仍是吞吐和尾TPOT基线。**固定PD的吞吐代价约1.3%–1.5%，p95 TPOT代价约1.6%。
4. **P借用不再是默认推荐。**只有在放宽TTFT/TPOT约束、且平均延迟或有限trace吞吐优先时，才有进一步研究价值。

## 9. 实现、证据与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_qos_scheduler.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_qos_scheduler.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_qos_scheduler/qwen35_qos_scheduler_v1.json`

修改：

- `model_validation/runners/tvsim2_qwen35/qwen35_mixed_service.py`新增`dram_policy=fair/prefill_priority`和`borrow_max_output_tokens`，默认参数保持P50/P51行为。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_qos_scheduler
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_mixed_service.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_mixed_service_sweep.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_qos_scheduler.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

P50/P51的12项兼容测试和P52新增5项测试已单独通过；完整151项Hybrid3D测试及16项ASAP7相关测试通过。不声称全仓库测试全部运行。

## 10. 尚未闭合与下一步

- QoS数值和trace均为合成假设；应继续做QoS阈值敏感性，而不是只保留1.05/1.10单点。
- Prefill优先仍是平均带宽流体模型，需在关键场景下推到操作级事件或真实内存后端。
- Lout门控依赖已知输出长度，不适用于真实EOS；后续应研究不依赖Lout的在线队列/等待门控。
- 当前只扫描gap=4P，不能覆盖全部到达率或稳态服务区域。
- Embedding、sampling、EOS、准入、完整闲置功率与power gating未闭合。
- 所有时间、能量和EDP均为模型proxy，不是硅测或物理签核结果。
