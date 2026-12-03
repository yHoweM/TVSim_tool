#!/usr/bin/env python3
"""DSE-81 multi-batch screening driver (P1, 2026-10-26).

81 configs x B in {8,16,32,64}, Qwen3-8B canonical (Lin2048/decode512).
All computation lives in model_validation/runners/dse81_multibatch.py
(single source); this driver only assembles rows and writes evidence.

Output: model_validation/evidence/dse81_multibatch.{json,csv}
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_validation.runners.dse81.dse81_ledger import CANON_DEC
from model_validation.runners.dse81_multibatch import (
    KV_TOK,
    B_POINTS,
    capacity_check,
    counts_qwen,
    energy_mb,
    makespan_mb,
    mblk_cap_kib,
    p_decode_cycles,
)
from model_validation.runners.dse81.dse81_ledger import U_DEC, U_PF

DSE = json.load(open(ROOT / "model_validation/evidence/dse81/dse81_area_energy.json"))
CFGS = DSE["configs"]
OUTJ = ROOT / "model_validation/evidence/dse81_multibatch.json"
OUTC = ROOT / "model_validation/evidence/dse81_multibatch.csv"

rows = []
for cfg in CFGS:
    for B in B_POINTS:
        mc = counts_qwen(B)
        e = energy_mb(cfg["p_sp_mib"], cfg["p_arrays_64x64"], mc)
        m = makespan_mb(cfg, mc)
        rows.append({
            "config_id": cfg["config_id"],
            "p_sp_mib": cfg["p_sp_mib"], "p_arrays_64x64": cfg["p_arrays_64x64"],
            "d_sp_kib": cfg["d_sp_kib"], "d_trees_64lane": cfg["d_trees_64lane"],
            "batch": B,
            "m_blk_cap": e["m_blk"], "prefill_weight_factor": e["factor"],
            "decode_route": e["decode_route"],
            "die_area_mm2": cfg["die_area_mm2"],
            "peak_tflops": cfg["peak_tflops"],
            "e_mac_p_j": round(e["e_mac_p_j"], 4), "e_mac_d_j": round(e["e_mac_d_j"], 4),
            "e_vector_j": round(e["e_vector_j"], 4), "e_sram_j": round(e["e_sram_j"], 4),
            "e_dram_3d_j": round(e["e_dram_3d_j"], 4),
            "e_total_3d_j": round(e["e_total_3d_j"], 4),
            "e_total_hbm3_j": round(e["e_total_hbm3_j"], 4),
            "e_per_token_3d_j": round(e["e_total_3d_j"] / (B * (2048 + 512)), 6),
            "ttft_s": round(m["ttft_s"], 4), "tpot_ms": round(m["tpot_s"] * 1e3, 4),
            "makespan_s": round(m["makespan_s"], 4),
            "limiter_prefill": m["limiter_prefill"], "limiter_decode": m["limiter_decode"],
            "avg_power_w": round(e["e_total_3d_j"] / m["makespan_s"], 3),
            "p_decode_fill_eff": (round(m["p_decode_fill_eff"], 4)
                                  if m["p_decode_fill_eff"] else None),
            "sp_port_overflow": m["sp_port_overflow"],
            "provenance": ("v3-canonical anchor (B16 reproduces measured-calibrated v3)"
                           if B == 16 else
                           "analytic scaling from the B16 anchor (no independent measurement)"),
        })

# ---- oversaturation probes (analytic, OUTSIDE the 81-point grid) ----
probes = []
for B in (16, 64):
    mc = counts_qwen(B)
    for tag, arr, tr in (("A8", 8, 16), ("T128", 1, 128)):
        cfg = {"p_sp_mib": 2, "p_arrays_64x64": arr, "d_sp_kib": 128,
               "d_trees_64lane": tr}
        m = makespan_mb(cfg, mc)
        mb = mblk_cap_kib(2, arr)
        probes.append({
            "probe": tag, "batch": B, "p_arrays": arr, "d_trees": tr,
            "p_sp_mib": 2, "m_blk_cap": mb,
            "note": "analytic out-of-grid probe (A=8 / T=128 not in the 81-point axes)",
            "ttft_s": round(m["ttft_s"], 4), "tpot_ms": round(m["tpot_s"] * 1e3, 4),
            "limiter_prefill": m["limiter_prefill"], "limiter_decode": m["limiter_decode"],
            "sp_port_overflow": m["sp_port_overflow"],
            "sp_read_demand_b_per_cyc": 128 * arr + 128 + 42 * arr,
            "sp_write_demand_b_per_cyc": 149 * arr,
            "dram_feed_demand_b_per_cyc": 128 * arr,
        })

# ---- per-B knees: minimal tier within 10% of the bandwidth floor ----
knees = {}
for B in B_POINTS:
    mc = counts_qwen(B)
    floor_t = (mc["wpb"] * CANON_DEC + mc["kv_r"]
               + B * CANON_DEC * KV_TOK) / (8192.0 * 1e9) / CANON_DEC * 1e3
    sat_point = 256 * B  # bandwidth identity: MAC/cyc = 256 weights/cyc x B
    if B < 32:
        tp = []
        for tr in (16, 32, 64):
            cfg = dict(CFGS[0]); cfg["d_trees_64lane"] = tr
            tp.append((tr, makespan_mb(cfg, mc)["tpot_s"] * 1e3))
        knee = next(tr for tr, v in tp if v <= floor_t * 1.10)
        knees[str(B)] = {"axis": "d_trees", "floor_ms": round(floor_t, 3),
                         "tpot_ms_by_tier": [round(v, 3) for _, v in tp],
                         "structural_saturation_macs_per_cyc": sat_point,
                         "knee": knee,
                         "note": "decode on D; SP/A do not move TPOT (single-pass decode)"}
    else:
        tp = []
        for a in (1, 2, 4):
            cfg = dict(CFGS[0]); cfg["p_arrays_64x64"] = a
            tp.append((a, makespan_mb(cfg, mc)["tpot_s"] * 1e3))
        knee = next(a for a, v in tp if v <= floor_t * 1.10)
        knees[str(B)] = {"axis": "p_arrays", "floor_ms": round(floor_t, 3),
                         "tpot_ms_by_tier": [round(v, 3) for _, v in tp],
                         "structural_saturation_macs_per_cyc": sat_point,
                         "knee": knee,
                         "note": "decode weight GEMMs on P (structural cycle model); "
                                 "attention GEMVs stay on D (concurrent)"}

out = {
    "schema": "dse81_multibatch_v1",
    "date": "2026-10-26",
    "workload": "Qwen3-8B, canonical Lin2048/decode512, B in {8,16,32,64}",
    "semantics": {
        "b16_anchor": "B16 rows reproduce the v3 canonical anchors exactly "
                      "(regression-tested); B8/B32/B64 = analytic scaling, marked",
        "decode_weight_reads": "weights read once per step for the whole batch: "
                               "DRAM weight bytes = WPB x 512, B-invariant",
        "routing": "m_threshold=32 frozen: B<32 decode weight GEMMs on D "
                   "(U_DEC=0.7247 measured calibration); B>=32 on P "
                   "(structural 64x64-OS cycle model, never U_DEC); per-seq M=1 "
                   "attention GEMVs stay on D always; PD concurrency on -> "
                   "phase time = max(legs), never sum",
        "p_decode_cycle_model": "cycles = L * Sigma_gemm ceil(B/64) * (K_c/64) * (N/A + 126); "
                                "K_c = K/16 per core; 126 = 64+64-2 fill/drain skew paid once "
                                "per (m_tile, k_slice); B64 fill eff 0.984 (p39 S4 ~97% "
                                "cross-check), B32 = 0.492 half fill",
        "attention": "block-diagonal per sequence: prefill attn MACs = L*B*nh*hd*Lin*(Lin+1), "
                     "never (B*Lin)^2",
        "capacity_b64": capacity_check(64),
        "u_constants": {"U_PF": round(U_PF, 4), "U_DEC": round(U_DEC, 4),
                        "note": "sp2048 measured anchors; P-decode uses the structural model "
                                "instead of U (assumption: no inter-layer bubbles beyond skew)"},
    },
    "knees_by_batch": knees,
    "oversaturation_probes": probes,
    "oe_confirmation_candidates": [
        "B64 decode-on-P at (SP2, A2, T16): sampled runner, check structural "
        "cycle model vs OE (fill/drain + skew)",
        "B32 boundary routing point (M=32 -> P): one sampled layer-step to pin "
        "the threshold boundary convention",
        "B8 TPOT at T32/T64: D-path U_DEC scaling check at half batch",
        "A=4 SP-port pressure point: (SP2, A4) prefill layer-step, check the "
        "808/512 B/cyc overflow stays non-binding under measured U",
    ],
    "rows": rows,
}
OUTJ.write_text(json.dumps(out, indent=1))
keys = list(rows[0].keys())
with open(OUTC, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"written {len(rows)} rows + {len(probes)} probes")
print("knees:", json.dumps(knees, indent=1))
for p in probes:
    print(p["probe"], f"B{p['batch']}", "tpot", p["tpot_ms"], "lim", p["limiter_decode"],
          "sp_ovf", p["sp_port_overflow"])
