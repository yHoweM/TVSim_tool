# P49 — Qwen3.5-9B 完整Lout序列积分与Held-out锚点验证

日期：2026-11-26  
状态：完成B=8、Lin=1024、Lout=256/512/1024的D4/D8与同硬件P-only序列积分；运行51个真实事件锚点和6个held-out中点，新增5项回归，完整134项Hybrid3D测试及16项ASAP7相关测试通过。

## 1. 为什么不能用首步TPOT直接乘Lout

P48只覆盖Prefill＋首个cached Decode。随着自回归生成，GQA历史KV逐token增长，128-token KV tile数量在边界跳变，事件依赖、DRAM/NoC流量、MAC和漏电积分均会变化。因此P49逐步处理history，而不是假设所有Decode step相同。

本轮采用**真实事件锚点＋区间内分段线性插值**，不是逐token全事件回放。所有插值结论都带有held-out误差，不能与完整逐事件仿真混称。

## 2. 序列定义

- Lout包含Prefill产生的第一个token；
- cached Decode步数为`Lout−1`；
- 第1个cached step的history=Lin=1024；
- 最后一个cached step的history=`Lin+Lout−2`；
- 因而Lout=256/512/1024分别执行255/511/1023个cached steps。

P41的端点约定与此一致。P48的“Prefill＋首步Decode”是P49序列的头部，而不是完整请求。

## 3. 真实事件锚点与held-out设计

D4、D8、P-only各运行17个序列锚点：

- 1024、1025和最终2046；
- 每个128-token KV边界的两侧：1152/1153、1280/1281……1920/1921；
- D侧使用7-cycle ASAP7 D-tree、1RW本地bank和P47共享激活producer路径；
- P-only使用P40/P41的8P Broadcast、1R1W P核口径。

另有history=1089和1985两个中点不参与插值，用于独立误差检查。总计57个真实事件点，其中51个为序列锚点、6个为held-out。

### Held-out最大绝对误差

| 模式 | cycles | active能量 |
|---|---:|---:|
| P-only | 0.018848% | 0.008418% |
| D4 | 0.005546% | 0.001251% |
| D8 | 0.001102% | 0.000258% |

所有held-out周期和能量误差均小于0.02%，并有回归阈值约束。这支持当前1024–2046 history范围内的分段插值proxy，但不证明其他范围或未测量step完全没有误差。

## 4. 积分方法

对每个step的history分别插值cycles和active能量，然后求和：

```text
decode_cycles = Σ cycles(history)
decode_time   = decode_cycles / 500 MHz
average TPOT  = decode_time / (Lout−1)
```

能量继续沿用P48口径：

- D-tree：D active能量＋Decode期间8P SRAM闲置漏电；
- P-only：P active能量＋Decode期间D SRAM/D-tree闲置漏电；
- 两者都加Prefill能量和Prefill期间D闲置漏电；
- 总EDP＝完整请求总能量×完整请求总时间。

## 5. 完整Lout结果

以下时间均为500 MHz模型proxy；总cycles保留分段积分结果。

| Lout | D硬件 / Decode | 平均TPOT | 总cycles | 总能量 | 总EDP |
|---:|---|---:|---:|---:|---:|
| 256 | D4 / P-only | **0.142762 s** | **18,729,671,063** | 274.392 J | 10,278.561 J·s |
| 256 | D8 / P-only | **0.142762 s** | **18,729,671,063** | 275.244 J | 10,310.471 J·s |
| 256 | D4 / D-tree | 0.149793 s | 19,626,155,130 | 180.322 J | 7,078.042 J·s |
| 256 | D8 / D-tree | 0.145084 s | 19,025,814,511 | **177.261 J** | **6,745.071 J·s** |
| 512 | D4 / P-only | **0.143018 s** | **37,068,642,010** | 530.201 J | 39,307.697 J·s |
| 512 | D8 / P-only | **0.143018 s** | **37,068,642,010** | 531.887 J | 39,432.686 J·s |
| 512 | D4 / D-tree | 0.150070 s | 38,870,370,162 | 341.725 J | 26,565.974 J·s |
| 512 | D8 / D-tree | 0.145349 s | 37,664,276,471 | **335.551 J** | **25,276.570 J·s** |
| 1024 | D4 / P-only | **0.143539 s** | **73,947,750,488** | 1,043.510 J | 154,330.471 J·s |
| 1024 | D8 / P-only | **0.143539 s** | **73,947,750,488** | 1,046.873 J | 154,827.871 J·s |
| 1024 | D4 / D-tree | 0.150623 s | 77,571,179,202 | 666.297 J | 103,370.812 J·s |
| 1024 | D8 / D-tree | 0.145879 s | 75,144,865,996 | **653.847 J** | **98,266.528 J·s** |

D4和D8 P-only的cycles/TPOT相同，因为P-only计算路径相同；能量差异来自不同D硬件在Prefill和Decode期间的闲置漏电。

## 6. 相对同硬件P-only的收益

| Lout | D配置 | 平均TPOT变化 | 总能量降低 | 总EDP降低 |
|---:|---|---:|---:|---:|
| 256 | D4 | +4.925% | 34.283% | 31.138% |
| 256 | D8 | +1.627% | **35.599%** | **34.580%** |
| 512 | D4 | +4.931% | 35.548% | 32.415% |
| 512 | D8 | +1.630% | **36.913%** | **35.899%** |
| 1024 | D4 | +4.935% | 36.149% | 33.020% |
| 1024 | D8 | +1.630% | **37.543%** | **36.532%** |

## 7. 当前架构判断

1. **完整Lout下D8同时取得最低能量和最低EDP。**这与P48首步时D4总能量略低不同：长Decode摊薄了D8在Prefill期间的额外闲置成本。
2. **P-only仍保持最低平均TPOT和最低总cycles。**D8的TPOT代价稳定在约1.63%，D4约4.93%；D-tree的角色仍是高能效Decode，不是最低延迟。
3. **Lout越长，D-tree能量/EDP优势越强。**D8能量降低从Lout256的35.599%升至Lout1024的37.543%，EDP降低从34.580%升至36.532%。
4. **这些数字是锚点插值序列proxy。**held-out误差很小，但仍不是逐token事件仿真、真实硬件测量或多请求服务结果。

## 8. 实现与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_lout_sequence.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_lout_sequence.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/qwen35_lout_sequence_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_lout_sequence/anchors/`

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence
QWEN35_LOUT_REBUILD=1 python -m model_validation.runners.tvsim2_qwen35.run_qwen35_lout_sequence
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_lout_sequence.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

证据保留每个step的插值cycles/active能量、全部锚点、held-out实际值与预测值，以及同硬件P-only对照。

## 9. 尚未闭合的限制

- 不是逐token事件回放；分段线性误差只由两个held-out history直接测量。
- 单请求顺序Prefill/Decode，不是多请求混合调度；没有尾延迟、队列或抢占。
- Embedding、sampling、EOS/early exit和生产kernel未建模。
- 闲置功率只含SRAM和D-tree静态漏电，完整vector/SFU/clock/NoC仍未闭合。
- 所有时间、能量和EDP均为500 MHz模型proxy，不是硅测或物理签核。

下一步可在此完整Lout基线上建立多请求Prefill/Decode混合服务，对比P-only、固定PD和可借用P核的吞吐、尾延迟与每token能耗。
