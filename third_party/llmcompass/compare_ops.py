"""
Compare native JSA op cycle estimates with LLMCompass/SCALE-Sim estimates.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from op_bridge import LLMCompassOpBridge


def native_tensor_cycles(m, n, k, tensor_ops_per_cycle=131072):
    """Mirror of core.py _tensor_cycles."""
    ops = 2 * m * n * k
    return math.ceil(ops / tensor_ops_per_cycle) if ops > 0 else 0


def main():
    bridge = LLMCompassOpBridge(str(Path(__file__).parent.parent / "hardware.json"))

    ops = [
        ("qk_tile", "matmul", {"M": 4096, "N": 4096, "K": 128}, "fp16"),
        ("pv_tile", "matmul", {"M": 4096, "N": 128, "K": 4096}, "fp16"),
        ("ffn.up", "matmul", {"M": 4096, "N": 13824, "K": 5120}, "int8"),
        ("ffn.down", "matmul", {"M": 4096, "N": 5120, "K": 13824}, "int8"),
        ("self.q", "matmul", {"M": 32760, "N": 5120, "K": 5120}, "int8"),
        ("softmax_tile", "softmax", {"M": 4096, "N": 4096}, "fp16"),
    ]

    print(f"{'op':20s} {'dtype':8s} {'native':>15s} {'llmcompass':>15s} {'ratio':>10s}")
    print("-" * 75)
    for name, op_type, shape, dtype in ops:
        llm_cycles = bridge.estimate(name, shape, op_type, dtype)
        if op_type == "matmul":
            native = native_tensor_cycles(shape["M"], shape["N"], shape["K"])
        else:
            # Native vector softmax placeholder: not directly comparable.
            native = None
        ratio = f"{native / llm_cycles:.3f}" if native and llm_cycles else "N/A"
        native_str = f"{native:,}" if native else "N/A"
        llm_str = f"{llm_cycles:,}" if llm_cycles else "N/A"
        print(f"{name:20s} {dtype:8s} {native_str:>15s} {llm_str:>15s} {ratio:>10s}")


if __name__ == "__main__":
    main()
