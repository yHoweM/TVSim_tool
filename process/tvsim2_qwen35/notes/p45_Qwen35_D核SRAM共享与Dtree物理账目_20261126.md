# P45 — Qwen3.5-9B 多D核SRAM共享与D-tree物理账目

日期：2026-11-26  
状态：完成D1/D2/D4/D8×B1/2/4/8×ideal/explicit共32点的物理重估；事件图已统一为ASAP7验证的7-cycle、II=1 D-tree流水并重建P43/P44，P45复用重建后的cycles和动态动作能量，替换逐核复制SRAM漏电，新增共享激活SRAM、D-tree面积与静态漏电。新增9项回归，完整114项Hybrid3D测试及16项ASAP7相关测试通过。

## 1. 本轮要闭合的问题

P44的D2系统EDP拐点依赖“每个D核都复制67个64-KiB bank”的保守假设。D8因此被赋予536个bank，而D1只有67个，实际上把全宽激活、状态工作区和流式buffer随核数重复计费。本轮改为：

- GDN state按head ownership分配，单个GDN层工作集为32×64 KiB；
- GQA历史KV双buffer和当前KV按4个KV group分配，每组130 KiB；
- 24 KiB convolution history仅分配给D0；
- 每核仅保留32 KiB权重FIFO和4 KiB流式tile buffer；
- state/KV工作buffer跨batch复用，不复制B份；
- 全宽激活进入一个全局共享SRAM，不随D核数复制；
- D-tree使用已综合的ASAP7面积和OpenSTA静态漏电，动态算术仍由动作系数计费。

这里只保存**逐层工作集**。所有层的持久state/KV仍位于DRAM，在每层处理时读入和写回；不是把32层状态全部驻留SRAM。

## 2. D-SRAM容量与bank组织

### 2.1 私有工作集

每个D核的私有容量需求为：

```text
GDN state       = 本核GDN head数 × 64 KiB
GQA KV          = 本核KV group数 × (2×64 + 2) KiB
conv history    = 24 KiB，仅D0
weight FIFO     = 32 KiB/core
stream tile     = 4 KiB/core
private banks   = ceil(上述总和 / 64 KiB)
```

D1的私有需求为2048+24+520+32+4=2,628 KiB，因此需要42个bank。D8中D0–D3各负责4个GDN head和1个KV group，D4–D7没有KV group，私有bank分别为7/7/7/7/5/5/5/5。

### 2.2 共享激活SRAM

按GDN全宽激活估计最大同时工作集：

```text
X + QKV + Z + Y = (4 + 8 + 4 + 4) × B KiB = 20B KiB
B=8              = 160 KiB
```

当前提供4×64 KiB=256 KiB共享SRAM。四个1024-bit bank的原始striped读能力为512 B/cycle，但只向P44激活路径暴露256 B/cycle，为写入和调度留余量。这是容量/带宽组织proxy，尚未完成逐bank写调度、地址映射和NoC拓扑闭合。

### 2.3 总容量不再随核数线性复制

| D核 | 私有banks | 共享banks | P45总banks | P45总容量 | P44旧banks |
|---:|---:|---:|---:|---:|---:|
| D1 | 42 | 4 | **46** | 2,944 KiB = 2.875 MiB | 67 |
| D2 | 42 | 4 | **46** | 2,944 KiB = 2.875 MiB | 134 |
| D4 | 44 | 4 | **48** | 3,072 KiB = 3.000 MiB | 268 |
| D8 | 48 | 4 | **52** | 3,328 KiB = 3.250 MiB | 536 |

bank容量、面积和漏电沿用64-KiB/1024-bit/1RW CACTI7校准proxy：0.0219967008 mm²和5.5983 mW/bank。P44时序使用1R1W本地端口，因此面积/漏电与时序的端口口径尚未完全一致。

## 3. D-tree面积与静态漏电证据

ASAP7 `bf16_dtree64`包含64个FP8乘法、63个BF16加法、六级寄存器规约，验证为II=1。综合和OpenSTA结果：

- 面积：0.00867846798 mm²/tree，94,230 cells；
- 500 MHz post-synthesis STA通过，worst slack 0.716176 ns；
- 静态漏电：5.423451967 µW/tree，其中sequential 0.987673 µW、combinational 4.435805 µW；
- vector lane：0.0617285853 mm²/core；
- 五级SFU：0.00041518008 mm²/pipeline，每核128条；
- D RF：0.001 mm²/core，仍是既有proxy。

OpenSTA默认活动下还报告了动态功率，但本轮**不加入该动态功率**，因为P44已经按FP8 MAC、BF16/FP32 vector/SFU动作计费，重复加入会双重计数。

B8/T16的D侧审计面积如下：

| 配置 | SRAM | D-tree | vector | SFU | RF | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 1.011848 | 0.138855 | 0.061729 | 0.053143 | 0.001 | **1.266575 mm²** |
| D2 | 1.011848 | 0.277711 | 0.123457 | 0.106286 | 0.002 | **1.521302 mm²** |
| D4 | 1.055842 | 0.555422 | 0.246914 | 0.212572 | 0.004 | **2.074750 mm²** |
| D8 | 1.143828 | 1.110844 | 0.493829 | 0.425144 | 0.008 | **3.181645 mm²** |

该面积只包含D侧SRAM/tree/vector/SFU/RF，不含P核、NoC、DMA、PHY、控制器和P&R开销，不能当作完整SoC面积。

## 4. 能量重估方法

对P44的每一行：

```text
E45 = E44_dynamic
    + Nbank_P45 × 5.5983 mW × t
    + D × T × 5.423451967 µW × t
```

其中`E44_dynamic = E44_total − E44_old_SRAM_leakage`，cycles和t完全保留P44结果。另保留固定8P×67-bank闲置SRAM漏电敏感性：

```text
Eidle = 8 × 67 × 5.5983 mW × t
```

DRAM/NoC/local SRAM动态字节、MAC、cycles均逐项守恒。B8/T16的D-tree静态漏电能量仅约15.0/26.2/50.0/98.1 µJ（D1/D2/D4/D8全batch），远小于SRAM和互连项；本轮排序变化主要来自移除多D核SRAM复制，而不是D-tree漏电。

## 5. 32点排序变化

以下均使用较保守的explicit activation。每个B沿用T=2B。

| B | 最低能量/batch | 最低active EDP/batch | 最低含8P闲置EDP/batch | 最小D侧面积 |
|---:|---|---|---|---|
| 1 | D2 | D2 | D4 | D1 |
| 2 | D2 | D4 | D8 | D1 |
| 4 | D2 | D4 | D8 | D1 |
| 8 | D4 | D8 | D8 | D1 |

P44中“active始终D1、含闲置B4/B8为D2”的结论不再成立。固定总工作集后，更多D核可以用缩短时间摊薄固定漏电，EDP拐点向D4/D8移动。

## 6. B8详细结果

以下已使用ASAP7的7-cycle流水重新构建P43/P44事件图，再执行P45物理重估。

| D1/D2/D4/D8，T16 | cycles | D侧面积 | 能量/batch | active EDP/batch | 含8P闲置EDP/batch |
|---|---:|---:|---:|---:|---:|
| D1 | 86,532,109 | **1.266575 mm²** | 0.022826 J | 0.003950 J·s | 0.015185 J·s |
| D2 | 75,478,236 | 1.521302 mm² | 0.022116 J | 0.003339 J·s | 0.011886 J·s |
| D4 | 71,997,640 | 2.074750 mm² | **0.022096 J** | 0.003182 J·s | 0.010959 J·s |
| D8 | **70,681,263** | 3.181645 mm² | 0.022409 J | **0.003168 J·s** | **0.010663 J·s** |

相对P42的8P Broadcast基线，含8P闲置EDP/batch在D1/D2/D4/D8分别降低约10.95%/30.30%/35.73%/37.47%。

但不能只报“D8最优”：

- D4相对D2的能量优势只有约0.088%，应视为模型内近似并列，而非稳健能耗结论；
- D8相对D4只降低1.828% cycles、0.436% active EDP和2.698%含闲置EDP；
- D8相对D4的D侧审计面积增加53.351%；
- 因此D8是当前EDP排序第一，D4是更保守的面积—能量—延迟折中候选，D1仍是最小面积点。

7-cycle修正只给每个D-tree事件增加1个排空周期，B8四个配置的cycles增加15,180/2,097/213/253，排序不变。D1事件数多且激活链更长，因此绝对增量最大；不能用统一加一个固定周期近似这次重建。

## 7. 实现与复现

新增：

- `model_validation/runners/tvsim2_qwen35/qwen35_dtree_physical.py`
- `model_validation/runners/tvsim2_qwen35/run_qwen35_dtree_physical.py`
- `model_validation/runners/asap7_calibration/run_asap7_dtree_power.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_dtree_physical.py`
- `model_validation/evidence/asap7/dtree64/power_result.json`
- `model_validation/evidence/asap7/dtree64/power.tcl`
- `model_validation/evidence/asap7/dtree64/power.rpt`
- `model_validation/evidence/tvsim2_qwen35/qwen35_dtree_physical/qwen35_dtree_physical_v1.json`

复现：

```bash
python -m model_validation.runners.asap7_calibration.run_asap7_dtree_power
QWEN35_DTREE_REBUILD=1 python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_decode
QWEN35_DTREE_PARTITION_REBUILD=1 python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_partition
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_physical
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_dtree_physical.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

## 8. 尚未闭合的限制

1. **端口不一致：**P45面积/漏电采用1RW SRAM bank，P44时序采用1R1W本地端口；共享激活的逐bank写调度也未闭合。
2. **compute漏电不完整：**只新增D-tree静态漏电，没有新增vector/SFU/clock的闲置或动态功率。
3. **系统功率不完整：**P侧只计固定SRAM闲置漏电；Prefill期间D闲置、完整NoC/DMA/PHY和混合服务未积分。
4. **物理证据等级：**D-tree事件延迟已与ASAP7 RTL统一为7 cycles、II=1，但ASAP7仍为post-synthesis、ideal wires；CACTI7为校准proxy，均不是P&R、foundry signoff或硅测。
5. **负载范围：**仍只有history=1024的首个cached Decode step，不是完整Lout、平均TPOT或混合Prefill/Decode结论。

本地bank的1RW/1R1W不一致由后续P46通过完整1RW事件重建处理；本文保留1R1W时序作为历史敏感性对照。共享激活producer的逐bank写调度仍未闭合，之后才适合把候选接入完整Prefill/Decode混合时间线。
