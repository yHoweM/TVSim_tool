# P34 — Qwen3.5 GDN Yg与Out projection统一地址/端口时间线

日期：2026-11-23  
状态：state/Yg/权重/X/Out staging已接入P33同一离散事件调度；六-bank/job的SP=4 MiB映射回放完成，五-bank/job全部配置不可回放；30项Hybrid3D测试通过。

## 1. 本轮回答的问题

P33证明五-bank/job在递归DAG内部可行，但Yg、Out projection、权重和X residual仍被留在外部串行背景中。本轮检查：

1. 单个512 KiB Yg宏块和32个V-head状态池如何映射到物理bank；
2. Out projection的Yg/权重读取、FP8输出staging、BF16 residual和X写回如何影响统一cycles；
3. P33的五-bank/job在新增事件后是否仍可行；
4. 能否不增加SP=4 MiB总bank数容纳Out staging。

所有结果仍以cycles为主。比较点为单P核、单GDN层、1024 tokens、8个128-token宏块、16个c=64 chunks、32个V heads、双job＋2 QK。

## 2. 新增事件与依赖

### 2.1 Yg收集

原`OutputAdd_h{head}_c{chunk}`现在同时表示：

```text
QdS + Intra
→ RMSNorm / SiLU(Z) / gating / FP8转换代理
→ 写入Yg[head, chunk%2]的8 KiB FP8切片
```

RMSNorm/SiLU(Z)使用串行vector/SFU宏代理：6个完整64×128 vector passes、2个完整SFU passes和1个64元素row-rsqrt pass；每个SFU pass附加4 cycles。它不是已验证的生产kernel或数值精度结论。

每head的16 KiB Yg slice由两个8 KiB chunk组成。一个宏块的完整Yg为：

```text
Yg[128,32,128] FP8 = 512 KiB
```

### 2.2 Out projection与residual

每宏块执行32个N tile：

```text
Yg[128,4096] × Wout[4096,128] → Out[128,128]
SA proxy = 4096 + 128 + 128 - 2 = 4,350 cycles/tile
Yg读取 = 512 KiB/tile，分布到8个Yg bank
权重读取 = 512 KiB/tile，通过2×16 KiB K-slice buffer反复流入
FP8 Out staging = 16 KiB/tile
BF16 residual + FP8转换：读取X 16 KiB和staging 16 KiB，写回X 16 KiB
```

采用两个16 KiB staging slot。`OutProj[n+2]`依赖`OutResidual[n]`，防止覆盖尚未消费的slot；vector residual可与后续SA projection重叠。

当前只有**单份512 KiB Yg**。宏块m>0的所有Yg写入都等待宏块m-1最后一个Out projection完成，避免覆盖仍被读取的Yg。双Yg需要额外512 KiB，不属于本轮SP=4映射。

## 3. SP=4 MiB物理bank映射

### 3.1 六-bank/job可行映射

| Bank编号 | 内容 | 容量与地址组织 |
|---|---|---|
| 0–31 | 32个V-head persistent state | 每head一个64 KiB bank，共2,048 KiB |
| 32–39 | 当前X宏块及residual写回 | 8×64=512 KiB；每bank四个16 KiB输出通道tile |
| 40–47 | 当前Yg宏块 | 8×64=512 KiB；每bank四个head，每head两个8 KiB chunk |
| 48–50 | 权重K-slice、Q/K/V/Z、b/a、conv | 32+96+8+56=192 KiB |
| 51–62 | 两个job的私有工作区 | 2×6×64=768 KiB；逐事件首适应地址 |
| 63 | 2个raw-QK＋2个Out staging | QK位于0/16 KiB，Out位于32/48 KiB，共64 KiB |
| **合计** |  | **64 banks＝4,096 KiB＝4 MiB** |

关键复用是：P33的QK bank只使用32 KiB，剩余32 KiB正好容纳两个Out FP8 staging tile。因此P34不需要为staging新增独立bank，但QK与Out共享同一1024 bit/cycle端口，冲突已进入事件调度。

六-bank映射预留了全部64个物理bank；job bank内部的空闲/碎片空间不能记作另一个独立pool的可用容量。当前没有剩余整bank供后续FIFO使用。

### 3.2 五-bank/job不再可行

五-bank静态映射只需62 banks，表面上有128 KiB整bank余量；但加入Yg/Out事件后，事件重排使job私有地址分配无法满足live set，最终出现无ready-op可推进的死锁。

- 128/256/512 lanes、1RW/1R1W共6种配置全部不可回放；
- 额外施加`QdS <- solve`门控后，1RW/1R1W仍不可回放；
- 相同调度改为六-bank/job后全部完成，实测job地址峰值为321 KiB。

因此，P33的“五-bank＋128 KiB余量”不能继续作为当前完整输出路径的候选。这里的五-bank失败是**当前FIFO、首适应地址和流量契约下的不可回放证据**，不是任意调度器的全局容量下界证明。

## 4. 统一时间线cycles

P33列只包含递归DAG及job/QK/state端口；P34列新增Yg、Out、权重、X和staging端口。`P24部分路径`则同时替换旧递归与旧Out串行背景，避免把P34层makespan增量误读为端到端增量。

| FP32 lanes | 端口 | P33递归cycles | P34统一cycles | P33部分路径cycles | P34部分路径cycles | 部分路径变化 |
|---:|---|---:|---:|---:|---:|---:|
| 128 | 1RW | 3,930,372 | 5,198,510 | 559,704,082 | 563,412,994 | +0.663% |
| 128 | 1R1W | 3,506,814 | 4,820,158 | 549,538,690 | 554,332,546 | +0.872% |
| 256 | 1RW | 2,898,180 | 4,052,462 | 534,931,474 | 535,907,842 | +0.183% |
| 256 | 1R1W | 2,474,622 | 3,625,424 | 524,766,082 | 525,658,930 | +0.170% |
| 512 | 1RW | 2,390,276 | 3,535,406 | 522,741,778 | 523,498,498 | +0.145% |
| 512 | 1R1W | 1,966,718 | 3,101,424 | 512,576,386 | 513,082,930 | +0.099% |

P34单层makespan明显增加，因为旧P33数字根本不含Out计算；P24背景本来就包含串行Out，所以替换后的部分路径仅变化0.099%–0.872%。本轮价值是把分离的账目放入同一事件时间线，而不是宣称Out projection带来加速。

## 5. 端口服务与staging反压

Out projection的本地读取在4,350-cycle SA服务内可容纳：

```text
权重bank：512 KiB / 128 B/cycle = 4,096 cycles < 4,350
每个Yg bank：64 KiB / 128 B/cycle = 512 cycles
staging写：16 KiB / 128 B/cycle = 128 cycles
```

但Out staging与QK共享物理bank，并与相邻residual发生端口竞争。观测到的vector Out-staging backpressure为：

| FP32 lanes | 1RW cycles | 1R1W cycles |
|---:|---:|---:|
| 128 | 964,168 | 987,450 |
| 256 | 1,017,900 | 987,450 |
| 512 | 1,017,900 | 987,450 |

这些stall是调度器空闲等待计数，不包含已计入operation service的端口传输时间；不能单独把stall相加当成总周期。当前结果说明：**容量上复用QK空闲半区成立，但端口并非免费。**

每层新增/显式化的主要本地流量为：

| 流量 | KiB/layer |
|---|---:|
| Yg写 | 4,096 |
| Yg读 | 131,072 |
| Out权重读 | 131,072 |
| Out staging写＋读 | 8,192 |
| X residual读＋写 | 8,192 |

权重的DRAM refill和NoC传输尚未计时，不能把上述本地读取当成完整系统流量或能耗。

## 6. 当前结论

1. **当前可行候选从P33五-bank退回六-bank/job。** SP=4 MiB可通过QK/Out bank复用完成统一输出路径回放，但不再保留整bank FIFO余量。
2. 单Yg和双Out staging的依赖已闭合；persistent state、Yg、X、权重和job/QK地址均具有明确bank位置。
3. 统一后的P24部分路径变化很小，说明旧串行Out背景与统一事件结果在该指标上接近；但资源占用、staging反压和容量可行性已经改变，不能继续引用P33作为完整GDN层cycles。
4. 五-bank是否可通过更换调度器、静态分配或原地覆盖恢复，仍可研究；当前没有证据支持直接冻结五-bank。

## 7. 结论边界

- QKV/Z/beta/decay projection仍在P24串行背景中，chunk输入仍假定t=0就绪；本轮闭合的是Yg与**Out projection**，不是全部projection。
- DRAM/NoC、权重refill、外部激活传输及其FIFO未进入时间线。
- RMSNorm/SiLU(Z)为宏代理；FP32 SA实现、混合精度数值正确性和实际kernel仍未验证。
- 当前是操作级端口占用模型，不是逐beat SRAM或RTL验证。
- P24替换值不是最终TTFT；完整FFN、Decode、能耗和热结论仍未闭合。

## 8. 可复算工件与验证

- 输出路径与地址：`model_validation/runners/tvsim2_qwen35/gdn_output_path.py`
- 联合调度：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`
- P34 runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_output_projection.py`
- 结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_output_projection/qwen35_gdn_output_projection_v1.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_output_projection.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_output_projection
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

验证结果：**30项Hybrid3D测试全部通过**。新增测试覆盖输出DAG依赖、Yg/X/staging地址、SP=4 bank账目、六-bank cycles、共享bank反压以及五-bank/QdS门控不可回放。

额外运行`simulator_tests/shared/unit simulator_tests/tvsim2_qwen35`时出现6项Ramulator适配失败，异常为外部后端返回非法`transaction_bytes=1443245440`；P34未触及Ramulator路径，该结果不计入本轮Hybrid3D通过数，需作为独立环境问题排查。

## 9. 下一步

接入QKV/Z/beta/decay projection与DRAM/NoC权重refill，在同一时间线记录bank读写和FIFO占用，重新检查六-bank映射与4,350-cycle Out服务是否仍能隐藏权重装载。随后再比较单/双Yg及FIFO容量，而不是预设五-bank或双Yg可行。
