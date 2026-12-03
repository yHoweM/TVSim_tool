# P26 — Qwen3.5 GDN V-head pair预取重叠与SRAM余量DSE

日期：2026-11-17  
状态：共享QK的计算收益和bank容量候选已量化；跨head缓冲live range与实际多端口时序仍需事件模型。

## 1. 研究问题

P25的solver/SA重叠端点假定可跨head排队，P25的337 KiB scratch则按一次处理一个V head/chunk估算。这里检查Qwen3.5的head grouping能否提供一个具体、较省buffer的重叠单元：一个K/Q head服务两个V head。

固定模型形状在P24所用的Transformers配置中为16个K head、32个V head、K/V维度128。[固定配置](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/configuration_qwen3_5.py#L613-L732) 参考fallback先把Q/K扩展到V-head数量，再计算`QKᵀ`；所以源程序会对每个V head表达一次QK GEMM，但两个V head实际使用同一Q/K向量。[head repeat与chunk计算](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L2691-L2704) [QKᵀ与decay应用](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L2757-L2773)

因此可把每个head的计算拆成：

```text
KβKᵀ：beta按V head变化，两个V head各算一次
QKᵀ：只由共享Q/K决定，可按K head只算一次
A_h = QKᵀ ⊙ D_h：pairwise decay按V head变化，各head单独做FP32逐元素乘
```

这是数学等价的硬件数据流优化候选，不是Transformers fallback现有的GEMM调用次序；逐元素乘、QK暂存及数值误差也要纳入实现审计。

## 2. SA工作量与每宏块时间情景

每个128-token外层宏块有两个64-token chunk；一个宏块/每P核的GDN递归包括32个V head×2 chunks。

| 计数项 | 未共享QK | 两个V head共享QK | 差值 |
|---|---:|---:|---:|
| 六项主GEMM的SA cycles / 128-token宏块 / P核 | 109,824 | 101,696 | −8,128 |
| QK MAC / 128-token宏块 / P核 | 33,554,432 | 16,777,216 | −16,777,216 |
| 需要做decay乘法的FP32元素 / 宏块 / P核 | — | 262,144 | +262,144 |

QK共享并没有消除`A_h`逐V-head的decay乘法。把它计入同一个FP32 vector吞吐敏感性后，针对P24原有部分关键路径得到：

| 假定FP32 MAC lanes/cycle | 每行依赖延迟 | 配对solver cycles/head-chunk | decay乘法cycles/宏块 | 六项GEMM范围内重叠的部分时间 | 完全串行的部分时间 |
|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 4,158/head-chunk | 2,048 | 1.033724 s | 1.072775 s |
| 256 | 2 | 2,142/head-chunk | 1,024 | 0.983785 s | 1.022837 s |
| 512 | 2 | 1,150/head-chunk | 512 | 0.969802 s | 0.998261 s |

256 lanes情景下，vector求解仍是资源需求较大的管线，QK共享主要降低MAC/SA工作，部分路径时间约0.9838 s。512 lanes情景下，SA侧变成瓶颈，QK共享让这项部分时间相对P24下降约3.12 ms。所有时间都未计入其它GDN vector/SFU、bank冲突、DRAM/NoC停顿和热约束，不能作为完整TTFT。

## 3. SRAM容量与bank余量

P25的单head/chunk求解scratch上界为337 KiB。为在head-0求解时预取head-1，保守多留：

| 第二个V head的额外暂存 | KiB |
|---|---:|
| V2、Kβ2/Vβ2 | 32 + 64 |
| decay2、T2、A2 | 48 |
| 衰减后的Kβ2 | 32 |
| 两个V head共享但需留存的raw QKᵀ tile | 16 |
| **额外暂存合计** | **192** |

据此，pair pipeline的scratch容量候选为`337+192=529 KiB/core`。沿用P20其余buffer逻辑量3,264 KiB，合计约3,793 KiB/core。按64 KiB容量bank估算：

| 映射假设 | 单head串行 | V-head pair预取/重叠 |
|---|---:|---:|
| scratch独立bank数 | 6 | 9 |
| 其他pool容量打包（权重双buffer可分区/双端口） | 59 / 64 banks | 62 / 64 banks |
| 权重ping-pong避免同bank读写冲突（两bank） | 60 / 64 banks | 63 / 64 banks |
| 最后一个映射剩余bank容量 | 4 banks =256 KiB | **1 bank =64 KiB** |

按总逻辑容量，pair pipeline约3,793 KiB，4 MiB仍能容纳；但若权重双buffer要独立bank，它只留下1个64 KiB bank给NoC FIFO、DRAM预取/返回缓冲、ECC/元数据等。若这些必需结构超过一个bank，4 MiB就不够，需比较5 MiB或缩减其他buffer。实际端口和live range未验证前，这只是容量账，不是物理闭合。

## 4. 研究结论

这里出现了明确的SRAM—时序折中：

- **337 KiB scratch：**单head/chunk顺序处理，bank余量较宽，但不能自动获得跨head重叠。
- **529 KiB scratch：**支持一个V-head pair的预取候选；4 MiB的粗粒度容量能装下，但独立bank划分后余量很紧。
- **QK共享：**可省下每P核每宏块16.78M MAC和8,128个SA proxy cycles；在256-FP32-lane敏感性中，solver仍掩盖了SA节省，性能收益主要出现在更高vector吞吐时。

因此当前优先级不是增加额外解码核，而是为8P Prefill核心做一份带生命周期的双head事件模型，联合输出`(TTFT, scratch peak, bank conflict, FIFO occupancy)`。如果目标FP32 datapath只有256 lanes左右，应重点量化solver竞争和SRAM代价；如果更快，QK共享与head-pair预取更有价值。

## 5. 可复算工件

- Runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_headpair_overlap.py`
- JSON：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_headpair_overlap/qwen35_gdn_headpair_overlap_v1.json`
- 运行命令：`python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_headpair_overlap`

本轮运行了该DSE runner生成结果；未运行测试套件。Runner的重叠时间采用资源需求端点，不是离散事件队列 makespan。

## 6. 对其他工件的影响

ICTA2027两页工作稿的Method D仍有P24指出的单位下三角符号问题，报告时间也还是P22历史值。若从本轮P26摘内容，需先同步c=64、QK pair sharing、solver/SRAM假设，并把尚未进入事件队列的数字标作敏感性，不应直接替换论文中的最终TTFT。
