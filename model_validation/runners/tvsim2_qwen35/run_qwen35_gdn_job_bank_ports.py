"""P33: audit per-job addresses and add private-bank port service to P32."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_intermediate_backpressure import (
    BANK_BYTES_PER_CYCLE,
    schedule_bounded_intermediates,
)
from model_validation.runners.tvsim2_qwen35.run_qwen35_gdn_recurrence_event_schedule import (
    build_recurrence_graph,
)
from tvsim_core.targets.qwen35 import (
    GDN_LAYERS,
    Qwen35PrefillConfig,
    audit_prefill_gdn_chunk64_rebaseline,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_job_bank_ports/"
    "qwen35_gdn_job_bank_ports_v1.json"
)

CONFIGURATIONS = (
    ("off", "off", "audit", 6),
    ("shared_1rw", "1rw", "audit", 6),
    ("shared_1r1w", "1r1w", "audit", 6),
    ("all_1rw", "1rw", "1rw", 6),
    ("all_1r1w", "1r1w", "1r1w", 6),
    ("all_1rw_5bank", "1rw", "1rw", 5),
    ("all_1r1w_5bank", "1r1w", "1r1w", 5),
)


def main() -> None:
    p24 = audit_prefill_gdn_chunk64_rebaseline(
        Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    )
    old_recurrent_sa_cycles_per_layer = 8 * 32 * 2 * 1716
    rows: list[dict[str, Any]] = []
    for name, shared_ports, job_ports, job_bank_count in CONFIGURATIONS:
        scratch = 321 if job_bank_count == 6 else 289
        for lanes in (128, 256, 512):
            graph = build_recurrence_graph(lanes, row_latency=2)
            for jobs, qk_tiles in ((1, 1), (2, 2)):
                row = schedule_bounded_intermediates(
                    graph,
                    jobs,
                    qk_tiles,
                    input_policy="last_use",
                    job_scratch_kib=scratch,
                    port_model=shared_ports,
                    job_port_model=job_ports,
                    job_bank_count=job_bank_count,
                )
                recurrent_cycles = row["makespan_cycles_per_gdn_layer"] * GDN_LAYERS
                partial_cycles = (
                    p24["macro_cycles"]["total"]
                    - old_recurrent_sa_cycles_per_layer * GDN_LAYERS
                    + recurrent_cycles
                )
                rows.append(
                    {
                        "configuration": name,
                        "fp32_vector_lanes_per_cycle": lanes,
                        **row,
                        "p24_replaced_partial_path_cycles": partial_cycles,
                    }
                )

    result = {
        "schema": "tvsim.qwen35_gdn_job_bank_ports.v1",
        "scope": {
            "one_p_core_one_gdn_layer": True,
            "input_policy": "last_use",
            "job_scratch_reservation_kib": {"six_bank": 321, "five_bank": 289},
            "job_bank_organization": "six-bank P32-compatible reservation and five-bank sensitivity; 64 KiB per job bank; dynamic first-fit addresses",
            "job_bank_bits_per_cycle": BANK_BYTES_PER_CYCLE * 8,
            "configurations": {
                "off": "P31 timing with job-address audit only",
                "shared_1rw/shared_1r1w": "P32 shared QK/state ports with job-address audit only",
                "all_1rw/all_1r1w": "six job banks; shared QK/state ports plus all modeled job-local reads/writes",
                "all_1rw_5bank/all_1r1w_5bank": "five job banks and 289-KiB scratch reservation; otherwise identical to all_1rw/all_1r1w",
            },
            "control_lifetime": "released only after both solve and Qd/Kd scale complete",
            "local_output_writes_kib": {
                "kv_scale": 64,
                "t_gemm": 16,
                "t_decay": 16,
                "decayed_kbeta": 32,
                "solve": 64,
                "a_decay": 16,
                "qd_kd_scale": 64,
                "kc_state": 32,
                "qd_state": 32,
                "vnew": 32,
                "intra": 32,
                "state_gemm": 64,
            },
            "local_read_contract": {
                "kv_scale": "K 32 + V 32 + control 1 KiB",
                "t_gemm": "K-beta 32 KiB",
                "t_decay": "T 16 + pairwise decay 16 KiB",
                "decayed_kbeta": "K-beta 32 + control 1 KiB",
                "solve": "T-decay 16 + decayed K-beta 32 + V-beta 32 + control 1 KiB; staging 32-KiB read and 32-KiB write",
                "a_decay": "pairwise decay 16 KiB; raw QK is charged to the shared QK bank",
                "qd_kd_scale": "Q 32 + K 32 + control 1 KiB",
                "kc_state/qd_state": "32-KiB job input; recurrent state is charged to its per-head state bank",
                "vnew": "solve 32 + KcS 32 KiB",
                "intra": "A-decay 16 + Vnew 32 KiB",
                "state_gemm": "Kd 32 + Vnew 32 KiB",
                "state_epilogue": "state-GEMM result 64 KiB; recurrent state is charged separately",
                "output_add": "QdS 32 + intra 32 KiB",
            },
            "port_service": "per bank: 1RW=(read+write)/128 B/cycle; 1R1W=max(read,write)/128 B/cycle; service=max(compute,all touched banks)",
            "port_occupancy": "each operation owns all touched banks for its complete service interval",
            "p24_partial_baseline_cycles": p24["macro_cycles"]["total"],
        },
        "results": rows,
        "limitations": [
            "First-fit addresses prove capacity for the replayed schedule, not a minimum-capacity or timing-optimal layout",
            "The address peak is measured on each configuration's own schedule and can be below the 321-KiB static reservation",
            "Weight, Yg, external projection, raw-QK contents and fixed-pool local ports remain outside the job-private model",
            "The traffic contract is operation-level and conservative; it is not beat-level SRAM or RTL verification",
            "DRAM/NoC, SFU, normalization/Z gating, FFN and thermal timing remain outside the recurrence graph",
            "FP32 SA implementation and mixed-precision numerical correctness remain unvalidated",
            "P24 replacement remains a partial path, not final TTFT",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        address = row["job_address"]
        peak = None if address is None else address["job_address_live_peak_kib"]
        print(
            f"config={row['configuration']:12s} lanes={row['fp32_vector_lanes_per_cycle']:3d} "
            f"jobs={row['job_capacity']} layer={row['makespan_cycles_per_gdn_layer']:9d} cycles "
            f"jobStall={row['sa_job_port_backpressure_cycles'] + row['vec_job_port_backpressure_cycles']:8d} "
            f"live={peak!s:>4s} KiB bank={row['scratch_peak_dedicated_bank_kib']:3d} KiB"
        )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
