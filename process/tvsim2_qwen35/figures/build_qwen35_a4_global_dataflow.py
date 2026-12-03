"""Build the Qwen3.5-9B four-SA streaming figure and auditable area estimate."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "process" / "tvsim_core" / "figures"
EVIDENCE_DIR = ROOT / "model_validation" / "evidence" / "tvsim_core"
BANK_JSON = ROOT / "archive" / "dense_gqa_legacy_20261112" / "model_validation" / "evidence" / "qwen3_8b_prefill_dse" / "fp8_physical_bank_area_cacti7" / "fp8_physical_bank_area_cacti7.json"
ASAP_JSON = ROOT / "model_validation" / "evidence" / "asap7" / "vector_sfu" / "vector_sfu_results.json"

plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc="#F5F7FA", ec="#34495E", fs=10):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=fc, ec=ec, lw=1.2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return patch


def arrow(ax, x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.1, color=color))


def area_estimate():
    bank_doc = json.loads(BANK_JSON.read_text(encoding="utf-8"))
    asap_doc = json.loads(ASAP_JSON.read_text(encoding="utf-8"))
    bank_area = {r["bank_type_id"]: r["calibrated_area_mm2_per_bank"] for r in bank_doc["bank_types"]}
    asap = {r["operator"]: r for r in asap_doc["results"]}
    banks = {
        "64kib_1024b_1RW": 63,
        "48kib_512b_1RW": 9,
        "40kib_512b_1RW": 1,
        "4kib_1024b_1RW": 8,
        "16kib_1024b_1RW": 4,
        "8kib_2048b_1R_1W": 1,
    }
    capacity_kib = 63 * 64 + 9 * 48 + 40 + 8 * 4 + 4 * 16 + 8
    assert capacity_kib == 4608
    sram = sum(bank_area[k] * n for k, n in banks.items())
    core = {
        "4x_64x64_SA_LLMCompass_proxy": 4 * 1.078,
        "SRAM_4p5_MiB_CACTI": sram,
        "4x_BF16_vector_ASAP7": 4 * asap["vector"]["synthesis"]["area_mm2"],
        "512x_SFU5_ASAP7": 512 * asap["sfu5"]["synthesis"]["area_mm2"],
        "control_legacy": 1.324,
        "regfile_legacy": 0.021,
    }
    core_total = sum(core.values())
    homogeneous = 16 * core_total + 62.23 + 20.0
    d_extra = (
        32 * 0.00867846798
        + asap["vector"]["synthesis"]["area_mm2"]
        + 128 * asap["sfu5"]["synthesis"]["area_mm2"]
        + 0.001
        + 8 * bank_area["16kib_1024b_1RW"]
    )
    return {
        "schema": "tvsim2_qwen35.qwen35_a4_demo_area.v1",
        "scope": "first-order area estimate, not P&R or foundry signoff",
        "cores": 16,
        "arrays_per_core": 4,
        "array_geometry": "64x64",
        "clock_mhz": 500,
        "sram_mib_per_core": 4.5,
        "physical_banks_per_core": banks,
        "sram_capacity_kib_per_core": capacity_kib,
        "core_area_breakdown_mm2": core,
        "core_area_mm2": core_total,
        "fixed_noc_hb_mc_pcie_mm2_legacy": 62.23,
        "dma_pr_margin_mm2_assumption": 20.0,
        "homogeneous_die_area_mm2": homogeneous,
        "optional_pd_dsp128_t32_die_area_mm2": homogeneous + 16 * d_extra,
        "target_80_160_mm2_met": homogeneous <= 160.0,
        "limitations": [
            "SA uses the legacy LLMCompass 1.078 mm2 FP16-PE proxy, not an FP8 P&R result",
            "SRAM uses calibrated CACTI organization-level banks; mux/broadcast/routing excluded",
            "62.23 mm2 fixed area and 20 mm2 margin are legacy assumptions",
            "No latency, power, thermal, or numerical-accuracy claim is made",
        ],
    }


def build_figure(area):
    fig = plt.figure(figsize=(18, 12), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.20, wspace=0.14)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    ax.set_title("A. 全局映射：16核＝8个双核组；每核4×64×64 SA", fontsize=15, weight="bold", loc="left")
    box(ax, 0.03, 0.78, 0.28, 0.14, "4层3D DRAM\n4×4 GiB＝16 GiB\n权重 / GDN状态 / KV cache", "#E8F1FB", fs=11)
    box(ax, 0.39, 0.78, 0.58, 0.14, "Qwen3.5-9B：8×[GDN,GDN,GDN,Full-GQA]\nB=8，Lin=Lout=1024；FP8 W/A，FP32递归状态", "#EAF7EA", fs=11)
    arrow(ax, 0.31, 0.85, 0.39, 0.85)
    pairs = [(0.04 + (i % 4) * 0.24, 0.48 - (i // 4) * 0.25) for i in range(8)]
    for i, (x, y) in enumerate(pairs):
        box(ax, x, y, 0.20, 0.17, f"Batch {i} → Core {2*i}/{2*i+1}\n每核：4 SA，16.384 TOPS\nT=64；X[64,4096]=256 KiB", "#FFF6E5", fs=9)
    ax.text(0.04, 0.12, "总算力：262.144 TOPS @ 500 MHz（仅峰值）\n核内4 SA独立处理head/N tile；核间仅需pair规约", fontsize=11, weight="bold")

    ax = axes[1]
    ax.set_title("B. 单核GDN流：投影 → Conv → 64-token chunk → Out", fontsize=15, weight="bold", loc="left")
    box(ax, 0.02, 0.82, 0.20, 0.10, "X[64,4096]\n256 KiB FP8", "#E8F1FB")
    box(ax, 0.28, 0.80, 0.31, 0.14, "QKV：W=16 MiB\nQ 64 KiB，K 64 KiB\nV 128 KiB；Z另128 KiB", "#FFF6E5", fs=10)
    arrow(ax, 0.22, 0.87, 0.28, 0.87)
    box(ax, 0.65, 0.80, 0.32, 0.14, "Depthwise Conv1D\n8192通道，kernel=4\n卷积状态12 KiB/core", "#F3E8F7", fs=10)
    arrow(ax, 0.59, 0.87, 0.65, 0.87)
    box(ax, 0.04, 0.54, 0.42, 0.17, "4 SA＝2个K组×2个V head\n每SA：Q/K[64,128] 8+8 KiB\nV 8 KiB；S[128,128] 64 KiB FP32", "#EAF7EA", fs=10)
    arrow(ax, 0.46, 0.80, 0.30, 0.71)
    box(ax, 0.53, 0.54, 0.43, 0.17, "16个chunk顺序扫描\nT/A/D[64,64]；U/Kc/Vnew[64,128]\n4,718,592 MAC/head/chunk＋三角求解", "#FDEDEC", fs=10)
    arrow(ax, 0.46, 0.625, 0.53, 0.625)
    box(ax, 0.12, 0.28, 0.34, 0.14, "Y＋Z → Gated RMSNorm\nYg[64,2048]＝128 KiB", "#E8F1FB", fs=10)
    arrow(ax, 0.50, 0.54, 0.34, 0.42)
    box(ax, 0.55, 0.28, 0.40, 0.14, "Out：W_half=8 MiB\n[64,2048]×[2048,4096]\n双核规约 → [64,4096]", "#FFF6E5", fs=10)
    arrow(ax, 0.46, 0.35, 0.55, 0.35)
    ax.text(0.04, 0.10, "当前层状态驻留：1 MiB/core；16核16 MiB/layer；24层最终384 MiB\n初始prefill从S=0开始；仅最终状态必须写回DRAM", fontsize=10.5)

    ax = axes[2]
    ax.set_title("C. Full-GQA与FFN：相同双核所有权，直接流式衔接", fontsize=15, weight="bold", loc="left")
    box(ax, 0.03, 0.78, 0.42, 0.14, "Full-GQA每核：8Q＋2KV\nQ/Gate各128 KiB；K/V各32 KiB/T\n4 SA一次处理4个Q head", "#EAF7EA", fs=10)
    box(ax, 0.54, 0.78, 0.43, 0.14, "Q[64,256]×Kᵀ → online softmax → ×V\nO_head[64,256]；Ktile=64时Score=4 KiB\n不生成全局[1024,1024] Score", "#FDEDEC", fs=10)
    arrow(ax, 0.45, 0.85, 0.54, 0.85)
    box(ax, 0.12, 0.55, 0.76, 0.12, "Context[64,2048]＝128 KiB/core → O投影 W_half=8 MiB → 双核规约\nK/V驻留：prefill 1 MiB/core；最终decode上下文2048时2 MiB/core", "#E8F1FB", fs=10)
    arrow(ax, 0.50, 0.78, 0.50, 0.67)
    box(ax, 0.03, 0.28, 0.42, 0.15, "FFN Gate/Up：每核N=6144\n各24 MiB权重；SA0/1 Gate，SA2/3 Up\n匹配[64,Ntile] → SiLU×Up", "#FFF6E5", fs=10)
    box(ax, 0.54, 0.28, 0.43, 0.15, "Down：K=6144，W_half=24 MiB\nH不形成全局[64,12288]\n双核规约 → [64,4096] → Residual", "#EAF7EA", fs=10)
    arrow(ax, 0.45, 0.355, 0.54, 0.355)
    ax.text(0.04, 0.10, "Decode：X[8,1,4096]全局32 KiB，但每batch M=1；\n24层GDN状态读写768 MiB/step＋最终KV读256 MiB/step（无跨step驻留时）", fontsize=10.5)

    ax = axes[3]
    ax.set_title("D. 每核4.5 MiB SRAM分区与一阶面积账", fontsize=15, weight="bold", loc="left")
    sram_lines = [
        "状态/KV池（时分复用）       2048 KiB",
        "X/Residual双缓冲               512 KiB",
        "QKV/Z/Context池                 512 KiB",
        "GDN/Attention工作区          768 KiB",
        "权重乒乓 8×48 KiB             384 KiB",
        "输出/规约/FIFO                  104 KiB",
        "Pair共享/交换                     192 KiB",
        "Reserve 48+40 KiB               88 KiB",
        "合计                                  4608 KiB",
    ]
    ax.text(0.03, 0.88, "\n".join(sram_lines), family=["DejaVu Sans Mono", "Droid Sans Fallback"], fontsize=10.5, va="top")
    area_text = (
        f"每核：SA {4*1.078:.3f} + SRAM {area['core_area_breakdown_mm2']['SRAM_4p5_MiB_CACTI']:.3f}\n"
        f"      Vector/SFU/Control/RF {area['core_area_mm2']-4*1.078-area['core_area_breakdown_mm2']['SRAM_4p5_MiB_CACTI']:.3f} mm²\n"
        f"      合计 {area['core_area_mm2']:.3f} mm²/core\n"
        f"16核内容 {16*area['core_area_mm2']:.2f} + 固定62.23 + 余量20\n"
        f"同构整die ≈ {area['homogeneous_die_area_mm2']:.2f} mm²\n"
        f"可选P/D DSP128/T32 ≈ {area['optional_pd_dsp128_t32_die_area_mm2']:.2f} mm²"
    )
    box(ax, 0.03, 0.05, 0.94, 0.31, area_text, "#FDEDEC", fs=11)
    ax.text(0.03, 0.01, "超过80–160 mm²目标；仅为CACTI/ASAP7/LLMCompass一阶估算，不是P&R签核。", fontsize=10, color="#A93226")

    fig.suptitle("Qwen3.5-9B 双核组流式数据流：B=8，Lin=Lout=1024，4×64×64 SA/core", fontsize=19, weight="bold", y=0.985)
    fig.savefig(OUT_DIR / "qwen35_a4_global_dataflow.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "qwen35_a4_global_dataflow.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    area = area_estimate()
    (EVIDENCE_DIR / "qwen35_a4_area_estimate.json").write_text(json.dumps(area, indent=2), encoding="utf-8")
    build_figure(area)
    print(json.dumps({"die_mm2": area["homogeneous_die_area_mm2"], "pd_die_mm2": area["optional_pd_dsp128_t32_die_area_mm2"]}, indent=2))


if __name__ == "__main__":
    main()
