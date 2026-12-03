"""DSE-81 multi-batch analytic screening (P1, 2026-10-26).

Batch points B in {8, 16, 32, 64} on the v3 81-config grid, Qwen3-8B canonical
(Lin2048 / decode512).  B16 reproduces the v3 anchors exactly (regression
test); B8/B32/B64 are analytic scalings (marked, no independent measurement).

Key semantics (frozen by user instruction):
- decode reads the full weights ONCE per step for the whole batch: DRAM weight
  bytes do NOT scale with B; MAC/KV/activation/vector scale with real work;
  MAC energy split MAC_P / MAC_D by routing;
- m_threshold = 32 (frozen): B < 32 -> decode weight GEMMs on D (U_DEC
  calibration); B >= 32 -> decode weight GEMMs on P (structural 64x64 OS
  cycle model with fill/drain skew + M fill rate; U_DEC is NEVER applied to
  P).  Per-seq M=1 attention GEMVs stay on D in all batches;
- PD concurrency on: decode phase time = max(P, D, DRAM, SP, vector legs),
  never a sum (no double counting);
- SP read/write port and vector legs apply to P-routed decode as well; the
  D-SP leg applies to the D path; prefill model unchanged from P0;
- attention is block-diagonal per sequence: scores scale as B x Lin^2, never
  as (B*Lin)^2.

P-side decode structural model (documented formulas):
  per core, per layer GEMM (M=B, K_c = K/16 per core, N):
    m_tiles = ceil(B/64)                    # 64-row tiles; fill = B/64
    cycles  = m_tiles * (K_c/64) * (N/A + SKEW)    # SKEW = 64+64-2 = 126
  i.e. per k_slice of 64: body = (N/A)/64 tiles x 64 cyc, skew paid once per
  (m_tile, k_slice) -- at B64: down-proj eff = 49152/(49152+1512) = 97.0%
  (p39 S4 "~97%" cross-check), B32 = half fill (32/64) at the same cycles.
"""
from __future__ import annotations

import math

from model_validation.runners.dse81.dse81_ledger import (
    BW_GBS,
    CANON_B,
    CANON_DEC,
    CANON_LIN,
    D_SP_PORT_B_PER_CYC,
    DRAM3D_PJ,
    HBM3_PJ,
    MAC_GMACS_PER_ARRAY,
    MAC_PJ,
    M_THRESHOLD,
    QWEN,
    SP_PORT_B_PER_CYC,
    SRAM_R_PJ,
    SRAM_W_PJ,
    U_DEC,
    U_PF,
    mblk_cap_kib,
)

# Qwen3-8B layer shapes (per linear, K x N), hardware dims
QWEN_LAYERS = 36
QWEN_H, QWEN_FFN = 4096, 12288
QWEN_NH, QWEN_NKV, QWEN_HD = 32, 8, 128
# (K, N) per GEMM group per layer
GEMMS = [(QWEN_H, QWEN_H + 2 * QWEN_NKV * QWEN_HD),   # qkv proj
         (QWEN_H, QWEN_H),                            # attn out
         (QWEN_H, 2 * QWEN_FFN),                      # up+gate
         (QWEN_FFN, QWEN_H)]                          # down
PARAMS_LAYER = sum(k * n for k, n in GEMMS)           # 192,937,984
WPB = QWEN["wpb"]
KV_TOK = QWEN["kv_tok"]
CTX_SUM = sum(CANON_LIN + t for t in range(1, CANON_DEC + 1))  # 1,179,904
SKEW = 64 + 64 - 2                                    # systolic fill+drain

B_POINTS = [8, 16, 32, 64]
CORES = 16


def counts_qwen(batch: int) -> dict:
    """Per-B action counts, Qwen3-8B canonical.  B16 must equal QWEN."""
    m_pf = batch * CANON_LIN
    macs_pf = m_pf * PARAMS_LAYER * QWEN_LAYERS \
        + QWEN_LAYERS * batch * QWEN_NH * QWEN_HD * CANON_LIN * (CANON_LIN + 1)
    # block-diagonal causal attention: QK^T+PV = 2*nh*hd per (seq, pair);
    # pairs = Lin*(Lin+1)/2 -> nh*hd*Lin*(Lin+1) per seq per layer
    macs_dec_gemm = CANON_DEC * batch * PARAMS_LAYER * QWEN_LAYERS
    macs_dec_attn = batch * CTX_SUM * 2 * QWEN_NH * QWEN_HD * QWEN_LAYERS
    kv_r = batch * CTX_SUM * KV_TOK
    kv_w = (m_pf + batch * CANON_DEC) * KV_TOK
    bs = batch / CANON_B
    return dict(
        batch=batch, m_pf=m_pf, wpb=WPB,
        macs_pf=macs_pf, macs_dec_gemm=macs_dec_gemm, macs_dec_attn=macs_dec_attn,
        kv_r=kv_r, kv_w=kv_w,
        vops_pf=QWEN["vops_pf"] * bs, vops_dec=QWEN["vops_dec"] * bs,
        e_vector=QWEN["e_vector"] * bs,
        resid_r=QWEN["resid_r"] * bs, resid_w=QWEN["resid_w"] * bs,
        dec_sp_r=QWEN["dec_sp_r"] * bs, dec_sp_w=QWEN["dec_sp_w"] * bs,
    )


def p_decode_cycles(batch: int, arrays: int) -> tuple[int, float]:
    """Structural 64x64-OS cycles for P-routed decode weight GEMMs (per core,
    per step, all layers) and the aggregate MAC fill efficiency."""
    m_tiles = math.ceil(batch / 64)
    cyc = 0
    macs = 0
    for k, n in GEMMS:
        k_c = k // CORES
        cyc += QWEN_LAYERS * m_tiles * (k_c // 64) * (n // arrays + SKEW)
        macs += QWEN_LAYERS * batch * k_c * n
    eff = macs / (arrays * 4096 * cyc)
    return cyc, eff


def energy_mb(cfg_sp: int, arrays: int, mc: dict) -> dict:
    """Five-component energy at (SP, A, B).  Routing by m_threshold=32."""
    mb = mblk_cap_kib(cfg_sp, arrays)
    f = math.ceil(mc["m_pf"] / mb)
    dram_w = mc["wpb"] * (CANON_DEC + f)          # decode weight bytes B-invariant
    dram_tot = dram_w + mc["kv_r"] + mc["kv_w"]
    on_p = mc["batch"] >= M_THRESHOLD             # user 2026-10-26 boundary: B>=32 -> P
    e_mac_p = (mc["macs_pf"] + (mc["macs_dec_gemm"] if on_p else 0.0)) * MAC_PJ / 1e12
    e_mac_d = (mc["macs_dec_attn"] + (0.0 if on_p else mc["macs_dec_gemm"])) * MAC_PJ / 1e12
    sp_r = (mc["resid_r"] + mc["wpb"] * f + mc["dec_sp_r"]
            + mc["wpb"] * CANON_DEC + mc["kv_r"] + mc["kv_w"])
    sp_w = (mc["resid_w"] + mc["wpb"] * f + mc["dec_sp_w"]
            + mc["wpb"] * CANON_DEC + mc["kv_r"] + mc["kv_w"])
    e_sram = (sp_r * SRAM_R_PJ + sp_w * SRAM_W_PJ) / 1e12
    e3 = e_mac_p + e_mac_d + mc["e_vector"] + e_sram + dram_tot * DRAM3D_PJ / 1e12
    eh = e_mac_p + e_mac_d + mc["e_vector"] + e_sram + dram_tot * HBM3_PJ / 1e12
    return dict(m_blk=mb, factor=f, e_mac_p_j=e_mac_p, e_mac_d_j=e_mac_d,
                e_vector_j=mc["e_vector"], e_sram_j=e_sram,
                e_dram_3d_j=dram_tot * DRAM3D_PJ / 1e12,
                e_dram_hbm3_j=dram_tot * HBM3_PJ / 1e12,
                e_total_3d_j=e3, e_total_hbm3_j=eh,
                dram_weight_read_bytes=dram_w, dram_total_bytes=dram_tot,
                decode_route="P" if on_p else "D")


def makespan_mb(cfg: dict, mc: dict) -> dict:
    """Four-leg first-order makespan at (config, B).  PD concurrency = max."""
    sp, arr, tr = cfg["p_sp_mib"], cfg["p_arrays_64x64"], cfg["d_trees_64lane"]
    mb = mblk_cap_kib(sp, arr)
    f = math.ceil(mc["m_pf"] / mb)
    # prefill (P0 model, unchanged)
    t_ideal_pf = mc["macs_pf"] / (CORES * arr * MAC_GMACS_PER_ARRAY * 1e9)
    t_comp_pf = t_ideal_pf / U_PF
    t_dram_pf = (mc["wpb"] * f + mc["m_pf"] * KV_TOK) / (BW_GBS * 1e9)
    sp_r_dem = 128 * arr + 128 + 42 * arr
    sp_w_dem = 149 * arr
    t_spr_pf = t_ideal_pf * sp_r_dem / SP_PORT_B_PER_CYC
    t_spw_pf = t_ideal_pf * sp_w_dem / SP_PORT_B_PER_CYC
    t_vec_pf = mc["vops_pf"] / (CORES * 4 * 64 * 1e9)
    t_pf = max(t_comp_pf, t_dram_pf, t_spr_pf, t_spw_pf, t_vec_pf)
    lim_pf = max({"compute": t_comp_pf, "dram": t_dram_pf, "sp_read": t_spr_pf,
                  "sp_write": t_spw_pf, "vector": t_vec_pf}.items(),
                 key=lambda kv: kv[1])[0]
    # decode
    t_dram_dec = (mc["wpb"] * CANON_DEC + mc["kv_r"]
                  + mc["batch"] * CANON_DEC * KV_TOK) / (BW_GBS * 1e9)
    t_attn_d = mc["macs_dec_attn"] / (CORES * tr * 64 * 1e9 * U_DEC)
    t_spd = (mc["dec_sp_r"] + mc["dec_sp_w"]) / (CORES * D_SP_PORT_B_PER_CYC * 1e9)
    t_vec_dec = mc["vops_dec"] / (CORES * 4 * 64 * 1e9)
    if mc["batch"] >= M_THRESHOLD:
        # decode weight GEMMs on P: structural cycles (no U fudge; assumption:
        # no inter-layer bubbles beyond skew) x SP port stretch if over port.
        # cyc is per core per decode STEP -> x512 steps for the phase.
        cyc, fill_eff = p_decode_cycles(mc["batch"], arr)
        t_p = cyc * CANON_DEC / 1e9
        stretch = max(1.0, sp_r_dem / SP_PORT_B_PER_CYC,
                      sp_w_dem / SP_PORT_B_PER_CYC)
        legs = {"compute_P_struct": t_p * stretch, "dram": t_dram_dec,
                "attn_D": t_attn_d, "sp_D": t_spd, "vector": t_vec_dec}
    else:
        legs = {"compute_D": (mc["macs_dec_gemm"] + mc["macs_dec_attn"])
                / (CORES * tr * 64 * 1e9 * U_DEC),
                "dram": t_dram_dec, "sp_D": t_spd, "vector": t_vec_dec}
        fill_eff = None
    t_dec = max(legs.values())
    lim_dec = max(legs.items(), key=lambda kv: kv[1])[0]
    return dict(t_prefill_s=t_pf, t_decode_s=t_dec, makespan_s=t_pf + t_dec,
                ttft_s=t_pf, tpot_s=t_dec / CANON_DEC,
                limiter_prefill=lim_pf, limiter_decode=lim_dec,
                p_decode_fill_eff=fill_eff,
                sp_port_overflow=sp_r_dem > SP_PORT_B_PER_CYC
                or sp_w_dem > SP_PORT_B_PER_CYC,
                prefill_weight_factor=f, m_blk=mb)


def capacity_check(batch: int) -> dict:
    mc = counts_qwen(batch)
    kv_gb = batch * (CANON_LIN + CANON_DEC) * KV_TOK / 1e9
    total = WPB / 1e9 + kv_gb
    return {"kv_gb": round(kv_gb, 2), "total_gb": round(total, 2),
            "per_core_gb": round(total / CORES, 2),
            "feasible": total <= 64.0 and total / CORES <= 4.0 * 1.0737}
