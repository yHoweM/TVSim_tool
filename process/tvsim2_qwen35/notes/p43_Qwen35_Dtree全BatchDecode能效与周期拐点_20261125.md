# P43 — Qwen3.5-9B D-tree全Batch Decode能效与周期拐点

日期：2026-11-25  
状态：完成单D核、全batch、共享线性层权重的D-tree事件图；扫描15个B/T/带宽点，并与同负载P-only比较cycles、DRAM/NoC、能量和EDP。新增11项D-tree测试，完整94项Hybrid3D回归通过。

## 1. 为什么需要D-tree基线

P40–P42的P-only采用一核一batch，body主要是M=1 GEMV。即使权重广播消除了重复DRAM读取，8P/B8的body端到端SA利用率仍只有0.6018%，NoC leaf仍需向8个核各交付一份权重。

本轮不直接假设“D核一定更快”，而是建立单D核全batch模型，检验：

- 跨batch共享线性层权重能否减少NoC和能耗；
- 64-lane reduction tree需要多少棵才能匹配存储带宽；
- 单D核是否会因状态/KV和依赖串行化而损失吞吐。

## 2. D-tree事件映射

### 2.1 共享线性层，复制逐batch工作

单D核同时处理B个batch：

- QKV/Z/b/a/Out、GQA Q/Gate/K/V/O、FFN和LM Head：所有batch共享同一权重流，M=B；
- GDN recurrence、GQA QK/PV/softmax、vector、GDN state和GQA KV：每batch独立事件；
- LM Head在单D核上覆盖完整1,940个逻辑N tile，无B=8的4-tile padding。

GDN每个state working set按batch串行复用：

```text
StateLoad[b] 必须等待 StateStore[b-1]
```

GQA历史双buffer和当前KV bank按batch复用：

```text
batch b的KV读取必须等待batch b-1对应group的全部PV consumer完成
```

因此不假设为了权重共享而把2 MiB GDN state和历史KV buffer复制B份。线性层小激活和FFN H仍保留全batch输入。

### 2.2 树时序与权重消费率

每棵树64个FP8乘法lane和BF16规约，II=1。2026-11-26起流水线延迟已统一为ASAP7 RTL验证的7 cycles；本文后续表格保留最初6-cycle proxy的历史结果，最新数值以重建证据为准。线性GEMV：

```text
cycles = ceil(N/T) × ceil(K/64) × B + 6
```

K=1的GDN外层状态更新采用短K任务打包：

```text
cycles = ceil(MAC/(64T)) + 6
```

权重平均消费率：

```text
64T/B bytes/cycle
```

所以：

| 外部带宽 | 平衡树数 |
|---|---:|
| 64 GB/s = 128 B/cycle | T=2B |
| 128 GB/s = 256 B/cycle | T=4B |

该公式说明树数量必须随batch和带宽一起定，不是固定64棵最好。

## 3. 64 GB/s主结果

每个B列出平衡树T=2B；P为P41相同B、Lin=1024首步，D为单D核。

| B | T | P cycles | D cycles | D/P速度 | D能量/batch | D EDP/batch | 能量/batch降低 | EDP/batch降低 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 66,763,953 | **64,713,189** | 1.0317× | 0.158739 J | 0.020545 J·s | 0.960% | 4.002% |
| 2 | 4 | 67,164,397 | **67,291,577** | 0.9981× | 0.082037 J | 0.011041 J·s | 39.442% | 39.328% |
| 4 | 8 | 67,976,857 | **72,490,825** | 0.9377× | 0.043694 J | 0.006335 J·s | 64.627% | 62.278% |
| 8 | 16 | 71,232,137 | **82,889,329** | 0.8594× | 0.024522 J | 0.004065 J·s | **79.512%** | **76.159%** |

主要结论：

- B1：D略快3.17%，但双方只有一个权重leaf，能量只降低0.96%。
- B2：周期基本相同，D能量/EDP已明显更低。
- B4：D cycles增加约6.65%，但EDP/batch降低62.28%。
- B8：D cycles增加约16.36%，聚合吞吐由P的56.154降至约48.26 token/s proxy；但能量/batch降低79.51%，EDP/batch降低76.16%。

因此D-tree当前最强的是**能效和EDP**，不是单核吞吐。B越大，P广播的重复leaf与多P SRAM漏电越明显，D的收益越大。

## 4. 树数量拐点

每个B均扫描T=B、2B、4B，B8另加T=64：

- T=B时计算不足，cycles约为平衡点的2倍；
- T=2B进入周期拐点；
- T=4B只再降低约0.1%–0.17% cycles；
- B8从T=16增至64，cycles仅从82,889,329降至82,798,441，收益0.110%。

“达到最佳cycles 1%以内的最小T”在B=1/2/4/8分别为2/4/8/16，与T=2B完全一致。由于树面积和compute leakage尚未计入，不能把过配树的微小EDP改善解释为架构最优。

### B8、128 GB/s对照

| D配置 | cycles | 相对8P Broadcast 128 GB/s速度 | EDP/batch降低 |
|---|---:|---:|---:|
| T=16 | 79,706,737 | 0.8537× | 75.812% |
| T=32 | 79,619,945 | 0.8547× | 75.846% |

128 GB/s下T=32为公式平衡点，但相对T=16只快0.109%。D/T16从64升至128 GB/s也只快约3.84%，说明私有state/KV、依赖和其他流服务已经成为限制，不能只靠提高DRAM带宽解决。

## 5. B8流量、能量和利用率来源

| 指标 | 8P Broadcast | 单D/T16 | 变化 |
|---|---:|---:|---:|
| DRAM总流量 | 8,477.375 MiB | 8,475.156 MiB | −0.0262% |
| NoC leaf总流量 | 54,663.375 MiB | **8,475.156 MiB** | **−84.4957%** |
| 总能量 | 0.957547 J | **0.196180 J** | **−79.512%** |
| EDP/batch | 0.017052 J·s | **0.004065 J·s** | **−76.159%** |
| 计算端利用率 | SA body 0.6018% | D-tree总体75.784% | 不同计算峰值口径 |

DRAM几乎不变是合理的：P广播已经从DRAM读取一份body权重，D也读取一份；差异主要来自LM padding和gather。D的核心收益来自：

1. 只有一份NoC leaf权重交付；
2. 只有一个D核的67-bank SRAM漏电，而不是8个P核；
3. 本地权重bank读写也只保留一份流；
4. D-tree在M=1/小批量GEMV上的有效MAC利用率更高。

上述利用率不代表相同面积或相同能耗/OP的直接优劣；D-tree面积、寄存器和compute leakage尚未闭合。

## 6. 实现与证据

新增：

- `model_validation/runners/tvsim2_qwen35/qwen35_dtree_decode_graph.py`
- `model_validation/runners/tvsim2_qwen35/run_qwen35_dtree_decode.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_dtree_decode.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/qwen35_dtree_decode_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_dtree_decode/cases/`

既有接口扩展：

- Decode图支持显式LM tile count，单D核覆盖完整词表；
- 全局权重流支持`weight_consumer_bytes_per_cycle`；
- Decode能量归一化按实际batch，而不再假定batch等于active core count。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_decode
QWEN35_DTREE_ONLY=d1_b8_t16_64GBps \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_decode
QWEN35_DTREE_REBUILD=1 \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_decode
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

## 7. 限制与下一步

- 单D核B8吞吐低于8P，不能宣称D-only全面优于P-only。
- D-tree RTL、BF16规约精度、寄存器、面积和compute leakage未闭合；当前只使用统一MAC系数。
- 67-bank D-SRAM是容量/漏电proxy，仍需联合bank面积与生命周期审计。
- P/D整机比较尚未加入Prefill期间D闲置和Decode期间P闲置的功率。
- 当前只扫history=1024首步，未做完整Lout或多D核。

下一步应做**多D核沿N/head切分**：保持全batch权重复用，通过多个独立N-slice恢复吞吐，再与P/D混合调度比较。若只增加D核却减少每核batch复用，可能重复P广播的问题，不能简单按核心数线性外推。
