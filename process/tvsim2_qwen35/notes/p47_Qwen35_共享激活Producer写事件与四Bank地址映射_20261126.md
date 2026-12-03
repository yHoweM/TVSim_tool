# P47 — Qwen3.5-9B 共享激活Producer写事件与四Bank地址映射

日期：2026-11-26  
状态：完成D1/D2/D4/D8×B1/2/4/8×ideal/explicit共32点重建；在P46的1RW事件—物理一致口径上，新增真实producer写事件、固定地址映射、共享SRAM动态能耗和保守半双工仲裁。新增8项回归，完整125项Hybrid3D测试及16项ASAP7相关测试通过。

## 1. 本轮闭合的范围

P46仍把explicit线性层输入当作共享存储/NoC流量proxy，没有说明数据由谁写入、写入哪里、读写如何仲裁。P47对**真实输入来源**建立写事件：

- `XLoad`：本层输入X；
- GDN `GatedRMSNorm`：输出投影的Y输入；
- GQA `Context`：O投影输入；
- GDN/GQA attention residual：FFN Gate/Up输入；
- `FFN_H`：FFN Down输入；
- `LMHeadGather`：LM Head输入。

FFN最终residual仍沿已审计的DRAM checkpoint路径写回，下一层由新的`XLoad`重新进入共享SRAM。因此不把FFN residual重复计入共享producer写入。

本轮只闭合**显式线性输入契约**的producer路径；GDN/GQA宏操作内部其他跨核tensor交付仍属抽象，不能声称整个模型的所有共享数据流都已完成逐bank实现。

## 2. 写事件与依赖契约

每个实际producer只写一次共享SRAM；所有读取该producer的线性N tile共享这份数据，而不是每核复制一份：

```text
producer完成
  → producer本地输出读取
  → SharedWrite（共享NoC＋共享SRAM写）
  → ActivationIn（共享SRAM读＋共享NoC＋consumer本地写）
  → 线性/LM N tile计算
```

每个`ActivationIn`只把真实输入producer的依赖替换为对应SharedWrite。LM Head原有的consumer/double-buffer排序依赖保留，不误认为数据生产者。

## 3. 四bank固定地址映射

物理组织为4×64 KiB、1024-bit、1RW，按128 B交错：

```text
bank = (byte_address // 128) % 4
```

固定区域如下，均按最大B=8布置：

| 区域 | 地址范围 | 容量 | 布局 |
|---|---|---:|---|
| X | 0–31 KiB | 32 KiB | batch×4 KiB |
| GDN Y | 32–63 KiB | 32 KiB | batch×4 KiB |
| GQA Context | 64–95 KiB | 32 KiB | batch×16 heads×256 B |
| Attention residual | 96–127 KiB | 32 KiB | batch×32 tiles×128 B |
| FFN H / LM输入 | 128–223 KiB | 96 KiB | batch×96 tiles×128 B；末层后由LM复用 |
| 余量 | 224–255 KiB | 32 KiB | 未分配 |

实际使用224 KiB，保留32 KiB余量。不同层复用相同区域，由已有的层间checkpoint依赖保护；H与LM输入复用由最终LM barrier保护。这是面向当前数据流的固定映射，不是通用动态分配器。

共享传输采用**单条256 B/cycle半双工流**：任一时刻只有一个共享读或写事件占用传输资源，因此不会在共享SRAM上发生同周期读写。四个bank的读写bytes在全部B上完全均衡。该设计保守且可审计，但不是逐beat NoC或cycle-accurate SRAM RTL。

## 4. 流量与动态能量

### 4.1 精确流量

原有显式线性输入读取保持：

```text
shared read = B × 60,592 KiB
```

新增producer写入：

```text
每GDN层：X 4 + Y 4 + attention residual 4 + H 12 = 24 KiB/B
每GQA层：X 4 + Context 4 + attention residual 4 + H 12 = 24 KiB/B
LM输入：4 KiB/B
shared write = B × (32×24 + 4) = 772B KiB
```

B8对应：

- 共享读：473.375 MiB；
- 共享写：6.03125 MiB；
- 合计：479.40625 MiB；
- producer写事件：`4,280×B+1 = 34,241`；
- 每bank读124,092,416 B、写1,581,056 B。

DRAM bytes和MAC不变。NoC activation新增producer写入部分；consumer本地写入和原有读取NoC不重复计费。

### 4.2 新增动态能量项

```text
producer-write NoC = write_bytes × 8 pJ/B
shared SRAM read   = read_bytes × 0.06452703125 pJ/B
shared SRAM write  = write_bytes × 0.11276171875 pJ/B
producer local read= write_bytes × 0.06452703125 pJ/B
```

SRAM/D-tree静态漏电按P47的新cycles重新积分；面积、bank数和树数量不变。

## 5. 32点结果

explicit配置的最优排序与P46一致：

| B | 最低能量/batch | 最低active EDP/batch | 最低含8P闲置EDP/batch |
|---:|---|---|---|
| 1 | D2 | D4 | D8 |
| 2 | D2 | D4 | D8 |
| 4 | D4 | D8 | D8 |
| 8 | D4 | D8 | D8 |

B8/T16详细结果：

| 配置 | P46 cycles | P47 cycles | 周期变化 | 能量/batch | active EDP/batch | 含8P闲置EDP/batch |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 154,543,993 | 154,562,489 | +0.012% | 0.027218 J | 0.008414 J·s | 0.044256 J·s |
| D2 | 81,190,473 | 81,307,505 | +0.144% | 0.022502 J | 0.003659 J·s | 0.013578 J·s |
| D4 | 74,686,377 | 74,751,543 | +0.087% | **0.022292 J** | 0.003333 J·s | 0.011716 J·s |
| D8 | 72,435,135 | **72,408,081** | −0.037% | 0.022546 J | **0.003265 J·s** | **0.011131 J·s** |

D8出现−0.037%是加入写事件后离散list scheduling仲裁顺序改变，不应解释为“增加通信使物理加速”；其active EDP相对P46基本持平，能量仍增加0.0377%。总体上producer写入与共享SRAM动态能耗很小，没有改变D4/D8排序。

## 6. 实现与复现

新增：

- `model_validation/runners/tvsim2_qwen35/qwen35_shared_activation.py`
- `model_validation/runners/tvsim2_qwen35/run_qwen35_shared_activation.py`
- `simulator_tests/tvsim2_qwen35/unit/test_qwen35_shared_activation.py`
- `model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/qwen35_shared_activation_v1.json`
- `model_validation/evidence/tvsim2_qwen35/qwen35_shared_activation/cases/`

调度器新增共享读写bytes及逐bank流量审计，理想激活路径保持零共享流量。

复现：

```bash
python -m model_validation.runners.tvsim2_qwen35.run_qwen35_shared_activation
QWEN35_SHARED_ACTIVATION_REBUILD=1 \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_shared_activation
QWEN35_SHARED_ACTIVATION_ONLY=d8_b8_t16_explicit_64GBps \
  python -m model_validation.runners.tvsim2_qwen35.run_qwen35_shared_activation
python -m pytest simulator_tests/tvsim2_qwen35/unit -q
```

## 7. 尚未闭合的限制

- 仅覆盖显式线性输入的真实producer；其他跨核GDN/GQA宏操作tensor仍需后续拆解。
- 地址复用依赖当前固定数据流和checkpoint/barrier，不是通用动态SRAM分配器。
- 共享传输是保守半双工操作级proxy，不是逐beat NoC或SRAM RTL。
- vector/SFU/clock、完整P/D闲置功率、Prefill期间D闲置仍未闭合。
- 仍只有history=1024的首个cached Decode step，没有完整Lout、平均TPOT或混合Prefill/Decode服务。

至此，当前D4/D8候选已具备7-cycle ASAP7 D-tree、1RW本地bank、共享激活容量/地址/producer写事件和能耗账目。下一步可以将两者接入完整Prefill/Decode混合时间线，同时保留上述宏操作与全SoC功率限制。
