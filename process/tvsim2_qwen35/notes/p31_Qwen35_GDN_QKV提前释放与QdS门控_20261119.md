# P31 — Qwen3.5 GDN Q/K/V提前释放与QdS门控的容量—周期折中

日期：2026-11-19  
状态：四种生命周期策略已完成离散事件扫描；所有结果以cycles为主，bank端口仍未建模。

> **P32更新：**pairwise-decay的16 KiB/job生命周期已补齐，它在T/A decay都完成后释放，不与求解峰值重叠，因此321/289 KiB峰值和本文容量结论不变。共享QK/state bank的1RW/1R1W服务与反压已在[P32](p32_Qwen35_GDN_stateQK端口反压_20261119.md)完成；容量仍为832 KiB，但端口开启后的cycles应使用v4结果，不能继续沿用本文v3周期。
>
> **P33更新：**地址审计将control最后使用修正为solve与Qd/Kd scale都完成；本文off峰值和cycles不变。全端口调度下实测峰值为289 KiB/job，五-bank/job方案以704 KiB独立bank预算复现相同cycles并留下128 KiB余量，详见[P33](p33_Qwen35_GDN_job私有bank地址与全端口_20261123.md)。

## 1. 对照设计

在P30的417 KiB/job基础上，加入两个独立开关：

```text
Q/K/V生命周期：
resident：97 KiB输入/控制驻留整个job
last_use：KV scale完成后释放V 32 KiB；
          Qd/Kd scale完成后释放Q/K 64 KiB；
          solve完成后释放beta/decay/cum-decay 1 KiB

QdS发射：
ungated：QdS只等待Qd/Kd和前chunk state，可提前于solve执行
gated：新增QdS <- solve依赖，避免QdS输出与solve live set重叠
```

四种策略使用相同SA/vector服务时间、raw QK credit和oldest-ready FIFO。Q/K/V提前释放只改变生命周期，不改变DAG和周期；QdS门控同时改变DAG和调度。

## 2. 单job实测live-range峰值

| 输入策略 | QdS门控 | 峰值KiB/job | 相对P30的417 KiB |
|---|---|---:|---:|
| resident | 否 | 417 | 0 |
| resident | 是 | 385 | −32 |
| last_use | 否 | **321** | −96 |
| last_use | 是 | **289** | −128 |

P30中提前QdS输出造成的32 KiB重叠可被门控消除；Q/K/V按最后使用释放则消除96 KiB驻留。两项叠加后峰值为289 KiB。

## 3. 双job＋2 QK的4 MiB容量账

固定非scratch池仍为3,264 KiB，4 MiB中job/QK预算为832 KiB。QK共32 KiB。

| 输入策略 | QdS门控 | 逻辑scratch | 独立bank容量 | 4 MiB状态 |
|---|---|---:|---:|---|
| resident | 否 | 866 KiB | 960 KiB | 超128 KiB |
| resident | 是 | 802 KiB | 960 KiB | 超128 KiB |
| last_use | 否 | **674 KiB** | **832 KiB** | **恰好装入，余0** |
| last_use | 是 | **610 KiB** | **704 KiB** | **装入，余128 KiB** |

因此，不需要扩大SRAM即可恢复双job：采用`last_use + QdS不门控`即可。若再门控QdS，可释放一个额外128 KiB bank预算，但需支付下表中的周期代价。

## 4. 双job＋2 QK周期结果

| FP32 lanes | 输入策略 | QdS门控 | 层makespan cycles | P24部分路径cycles |
|---:|---|---|---:|---:|
| 128 | resident | 否 | 2,747,394 | 531,312,610 |
| 128 | resident | 是 | 2,747,712 | 531,320,242 |
| 128 | last_use | 否 | **2,747,394** | **531,312,610** |
| 128 | last_use | 是 | 2,747,712 | 531,320,242 |
| 256 | resident | 否 | 1,545,018 | 502,455,586 |
| 256 | resident | 是 | 1,626,426 | 504,409,378 |
| 256 | last_use | 否 | **1,545,018** | **502,455,586** |
| 256 | last_use | 是 | 1,626,426 | 504,409,378 |
| 512 | resident | 否 | 1,032,986 | 490,166,818 |
| 512 | resident | 是 | 1,114,394 | 492,120,610 |
| 512 | last_use | 否 | **1,032,986** | **490,166,818** |
| 512 | last_use | 是 | 1,114,394 | 492,120,610 |

Q/K/V提前释放不增加任何cycles，并严格优于resident策略：相同makespan、较小容量。因此当前默认候选更新为：

```text
SP=4 MiB/Core
双独立job＋2个raw-QK tile
Q/K/V按最后使用释放
QdS允许提前于solve发射
job live peak = 321 KiB
scratch = 2×321＋32 = 674 KiB
独立bank = 2×384＋64 = 832 KiB
```

## 5. QdS门控是否值得

门控使双job bank预算从832降到704 KiB，但层makespan变化为：

```text
128 lanes：+318 cycles（事件重排，基本持平）
256 lanes：+81,408 cycles，约+5.27%
512 lanes：+81,408 cycles，约+7.88%
```

单job门控的代价更明显：

```text
128 lanes：2,894,974 → 3,025,022 cycles
256 lanes：1,772,734 → 1,919,166 cycles
512 lanes：1,219,806 → 1,374,430 cycles
```

所以QdS门控不是当前默认方案。只有后续bank/FIFO必须再释放128 KiB，且这些周期代价可接受时，才作为备选。

## 6. 结论边界

- 4 MiB容量闭合仍限于当前逻辑池和64 KiB独立bank容量账；没有额外FIFO余量。
- 321 KiB/job依赖Q/K/V最后使用语义；实际kernel必须保证共享QK生成和后续consumer不读取已释放地址。
- QdS提前发射需要32 KiB输出buffer与solve工作区并存，已计入321 KiB峰值。
- 当前cycles不是最终TTFT；projection、SFU、DRAM/NoC、bank端口、norm/Z门控和FP32实现仍未闭合。

## 7. 可复算工件与验证

- Runner：`model_validation/runners/tvsim2_qwen35/run_qwen35_gdn_intermediate_backpressure.py`
- 新版结果：`model_validation/evidence/tvsim2_qwen35/qwen35_gdn_intermediate_backpressure/qwen35_gdn_intermediate_backpressure_v3.json`
- 测试：`simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_intermediate_backpressure.py`

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure
python -m pytest simulator_tests/tvsim2_qwen35/unit/test_qwen35_gdn_intermediate_backpressure.py simulator_tests/tvsim2_qwen35/unit/test_qwen35_prefill_sram_dse.py -q
```

验证结果：**17项测试全部通过**。新增测试覆盖321/289 KiB峰值、832/704 KiB bank容量、QdS新增依赖和各配置cycles。

## 8. 下一步

将当前`last_use + ungated QdS`双job调度接入具体bank端口：为state pool、两个job工作区和QK bank建立地址映射，按1RW或1R1W端口建模读写服务与冲突，再检查832 KiB容量闭合是否仍能维持这些cycles。
