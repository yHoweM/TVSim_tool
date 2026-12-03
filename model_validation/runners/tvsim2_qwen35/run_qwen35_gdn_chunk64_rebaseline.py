"""Generate a P24 rebaseline of the Qwen3.5 GDN 64-token fallback chunks."""
from __future__ import annotations

import json
from pathlib import Path

from tvsim_core.targets.qwen35 import (
    Qwen35PrefillConfig,
    audit_prefill,
    audit_prefill_gdn_chunk64_rebaseline,
)

OUTPUT = Path(
    "model_validation/evidence/tvsim2_qwen35/qwen35_gdn_chunk64_rebaseline/"
    "qwen35_gdn_chunk64_rebaseline_v1.json"
)


def main() -> None:
    config = Qwen35PrefillConfig(sp_mib=4, ffn_mode="full_h")
    old = audit_prefill(config)
    rebased = audit_prefill_gdn_chunk64_rebaseline(config)
    result = {
        "schema": "tvsim.qwen35_gdn_chunk64_rebaseline.v1",
        "historical_p22": {
            "ttft_ideal_s": old["ttft_ideal_s"],
            "ttft_macro_s": old["ttft_macro_s"],
            "mac_count": old["mac_count"],
            "macro_cycles_total": old["macro_cycles"]["total"],
        },
        "reference_chunk64_rebaseline": rebased,
        "delta_vs_p22": {
            "ideal_cycles": rebased["cycles"]["total"] - old["cycles"]["total"],
            "ideal_time_s": rebased["ttft_ideal_s"] - old["ttft_ideal_s"],
            "tier1_cycles": rebased["macro_cycles"]["total"] - old["macro_cycles"]["total"],
            "tier1_time_s": rebased["ttft_macro_s"] - old["ttft_macro_s"],
            "mac_count": rebased["mac_count"] - old["mac_count"],
        },
        "interpretation": (
            "The 64-token fallback changes both useful MAC count and SA wavefront "
            "cycles. The revised Tier-1 time remains a partial estimate and excludes "
            "triangular solve, FP32/vector work, memory service and backpressure."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("case: 8P, B=8, Lin=1024, SP=4 MiB/core, full-H FFN")
    print(
        "P22 ideal/Tier-1: "
        f"{old['ttft_ideal_s']:.9f} s / {old['ttft_macro_s']:.9f} s"
    )
    print(
        "c64 rebaseline ideal/Tier-1: "
        f"{rebased['ttft_ideal_s']:.9f} s / {rebased['ttft_macro_s']:.9f} s"
    )
    print(f"MAC delta: {result['delta_vs_p22']['mac_count']:,}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
