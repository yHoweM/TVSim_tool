# P54 — Qwen3.5-9B D核数量完整Lout硬件DSE

日期：2026-11-30  
状态：建立D1/D2/D4/D8×P-only/D-tree×Lout=256/512/1024的24行统一对照；D1/D2新增真实事件锚点和held-out中点，D4/D8与P-only复用P49。

## 1. 本轮目的

P49只比较D4/D8，P53的QoS分析也固定在D8，因此尚不能回答D核数量增加后能量、EDP、延迟和D侧面积如何共同变化。P54回到硬件维度，补全D1/D2的完整Lout序列，形成同一8P系统上的D核数量DSE。

本轮不扫描P核数、SA、P-SRAM、每D核树数或DRAM配置，不能称为完整硬件空间全局最优。

## 2. 硬件与事件口径

- P侧固定为8P、128×128 FP8 SA、67 banks＝4.1875 MiB/core；
- D核数量为1/2/4/8，每核16棵64-lane D-tree；
- D-tree统一为ASAP7验证的7-cycle、II=1；
- D本地bank统一为64-KiB/1024-bit/1RW；
- 显式线性输入包含P47共享激活producer写事件、4-bank地址映射和半双工互连；
- B=8、Lin=1024，Lout包含Prefill首token，cached Decode为Lout−1；
- D1/D2各运行17个真实事件锚点和history=1089/1985两个held-out中点，共38个新事件点；
- D4/D8及P-only沿用P49锚点，不重复生成。

## 3. 统一能量记账

为避免不同阶段的闲置项重复计算，24行统一采用：

```text
总能量 = Prefill动态能量
       + 全部cached Decode动态能量
       + (P-SRAM静态功率 + D-SRAM/D-tree静态功率) × 完整请求时间
```

其中Prefill动态能量从P39总能量中扣除其P-SRAM漏电项；Decode动态能量按history在真实锚点之间分段插值。P/D静态功率在完整时间线上始终开启，不假设power gating。

该公式应先复现P49的D4/D8/P-only共12行，再用于D1/D2；cycles和能量误差均纳入证据。

## 4. 结果

### 4.1 插值与基线复现验证

- D1 held-out最大绝对误差：cycles 0.012137%、active能量0.004441%；
- D2 held-out最大绝对误差：cycles 0.011537%、active能量0.002687%；
- 所有新held-out误差均小于0.02%；
- 统一能量公式复现P49的12行时，cycles误差为0，能量最大绝对误差仅`2.23e-14%`。

### 4.2 D8同时取得最低能量和EDP

| Lout | 最低能量/EDP配置 | 总cycles | 平均TPOT | 总能量 | 总EDP |
|---:|---|---:|---:|---:|---:|
| 256 | **8P+D8 D-tree** | 19,025,814,511 | 0.145084 s | **177.261 J** | **6,745.071 J·s** |
| 512 | **8P+D8 D-tree** | 37,664,276,471 | 0.145349 s | **335.551 J** | **25,276.570 J·s** |
| 1024 | **8P+D8 D-tree** | 75,144,865,996 | 0.145879 s | **653.847 J** | **98,266.528 J·s** |

三种Lout下，D8相对同硬件P-only的能量降低35.599%/36.913%/37.543%，EDP降低34.580%/35.899%/36.532%。P-only在不同D闲置硬件上的计算cycles完全相同，仍取得最低总cycles和平均TPOT；D8的TPOT代价约1.63%。

### 4.3 D4是面积敏感的折中点

D8相对D4：

| Lout | cycles降低 | 能量降低 | EDP降低 | D侧面积增加 |
|---:|---:|---:|---:|---:|
| 256 | 3.059% | 1.697% | 4.704% | 53.351% |
| 512 | 3.103% | 1.807% | 4.854% | 53.351% |
| 1024 | 3.128% | 1.868% | 4.938% | 53.351% |

D1/D2/D4/D8的D侧审计面积分别为1.266575/1.521302/2.074750/3.181645 mm²。D8在能量和EDP上全胜，但相对D4只降低约1.7%–1.9%能量，面积却增加53.351%。因此：

- **不计面积、以能量或EDP为主：D8是当前D核扫描最优；**
- **面积约束较强：D4仍是重要折中候选；**
- **最低TPOT：P-only；**
- **D1在B8完整Lout下不合理。**其D-tree能量和EDP反而高于同硬件P-only，例如Lout1024为1,207.751 J和388,732.76 J·s，而P-only为1,041.816 J和154,079.87 J·s；
- D2虽优于同硬件P-only，但在三种Lout下均未取得最低能量、EDP或TPOT。

P54强化了8P+D8的能效主候选地位，但结论仅限于本次D1/D2/D4/D8扫描；D4与D8的面积—能量Pareto关系不能被“D8全面最优”替代。

### 4.4 验证状态

P54新增5项测试通过；既有155项Hybrid3D测试与16项ASAP7相关测试也已通过，合计当前160项Hybrid3D覆盖。未声称全仓库测试全部运行。

## 5. 实现、证据与复现

新增：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_dcore_lout_dse.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_dcore_lout_dse.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_dcore_lout_dse/qwen35_dcore_lout_dse_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_dcore_lout_dse/anchors/`

修改：

- `model_validation/runners/tvsim2_qwen35/run_qwen35_lout_sequence.py`的`run_anchor()`增加可选输出目录，默认P49行为不变。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_dcore_lout_dse
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_dcore_lout_dse.py -q
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

## 6. 限制

- 只扫描D核数量，不是P/D核数、SA、SRAM和DRAM的全空间DSE；
- D1/D2完整Lout仍使用真实锚点间分段插值，不是逐token全事件回放；
- D侧面积不包含P核、NoC、DMA、PHY、控制器和P&R余量；
- 本轮是单请求顺序Prefill/Decode，不替代P50–P53多请求服务模型；
- Embedding、sampling、EOS、生产kernel、完整闲置功率和power gating未闭合；
- 所有时间、能量、EDP和面积均为模型或ASAP7/CACTI proxy，不是硅测或物理签核。
