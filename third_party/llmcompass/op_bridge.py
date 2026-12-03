"""
Op-level bridge between JSA simulator workload ops and LLMCompass.

The bridge maps the tensor/vector ops produced by json_builder to equivalent
LLMCompass op shapes and returns cycle estimates.  It is intentionally
decoupled from core.py so that:
  1. JSA simulator can run without LLMCompass/scalesim installed.
  2. When LLMCompass is available, individual ops can be validated/calibrated.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

try:
    from third_party.llmcompass.hardware_adapter import LLMCompassBridge
except ImportError:
    # Allow import even if LLMCompass is not installed.
    LLMCompassBridge = None


class LLMCompassOpBridge:
    """
    For each op in a JSA workload, estimate cycles using LLMCompass.

    Current coverage:
      - tensor GEMMs (q, k, v, out, ffn.up, ffn.down, cross.q, etc.)
      - attention qk_tile, pv_tile
      - softmax_tile, layernorm

    Not covered (fall back to native model):
      - sageattn2pp approximations / sparse gather-scatter
      - Cache-DiT state load/store/judge/recover
      - vector reductions / custom norms not matching LLMCompass LayerNorm
    """

    def __init__(self, hardware_json_path: str, matmul_engine: str = "roofline"):
        """
        Args:
            hardware_json_path: path to JSA hardware.json.
            matmul_engine: "roofline" (fast, optimistic) or "scalesim"
                (cycle-level SCALE-Sim via LLMCompass compile_and_simulate).
        """
        if LLMCompassBridge is None:
            raise RuntimeError(
                "LLMCompass/scalesim dependencies not available. "
                "Install LLMCompass requirements before using the op bridge."
            )
        self.bridge = LLMCompassBridge(hardware_json_path)
        self.device = self.bridge.get_device()
        if matmul_engine not in ("roofline", "scalesim"):
            raise ValueError(f"matmul_engine must be 'roofline' or 'scalesim', got {matmul_engine!r}")
        self.matmul_engine = matmul_engine

    def estimate(
        self,
        op_name: str,
        shape: Dict[str, int],
        op_type: str = "matmul",
        dtype: str = "int8",
    ) -> Optional[int]:
        """
        Estimate cycles for one op.

        Args:
            op_name: human-readable op name (for logging/lookup).
            shape: dict with keys depending on op_type.
                   matmul: {M, N, K}
                   softmax/layernorm: {M, N}
            op_type: 'matmul', 'softmax', 'layernorm'.
            dtype: 'int8', 'fp16', 'bf16', 'fp32'.

        Returns:
            Integer cycle count, or None if op_type is not supported.
        """
        if op_type == "matmul":
            M = shape["M"]
            N = shape["N"]
            K = shape["K"]
            if self.matmul_engine == "scalesim":
                return self.bridge.matmul_cycles(M, N, K, dtype)
            return self.bridge.roofline_matmul_cycles(M, N, K, dtype)

        if op_type == "softmax":
            M = shape["M"]
            N = shape["N"]
            return self.bridge.softmax_cycles(M, N, dtype)

        if op_type == "layernorm":
            M = shape["M"]
            N = shape["N"]
            return self.bridge.layernorm_cycles(M, N, dtype)

        return None

    def compare_with_native(
        self,
        op_name: str,
        native_cycles: int,
        shape: Dict[str, int],
        op_type: str = "matmul",
        dtype: str = "int8",
    ) -> Dict:
        """Return both LLMCompass and native cycle estimates side-by-side."""
        llm_cycles = self.estimate(op_name, shape, op_type, dtype)
        ratio = native_cycles / llm_cycles if llm_cycles else None
        return {
            "op_name": op_name,
            "op_type": op_type,
            "shape": shape,
            "dtype": dtype,
            "native_cycles": native_cycles,
            "llmcompass_cycles": llm_cycles,
            "ratio_native_to_llmcompass": ratio,
        }


def _extract_matmul_shapes_from_workload(workload_json_path: str) -> List[Dict]:
    """
    Temporary helper: scan workload.json for ops that are obviously Matmuls.
    In the future this should consume the DAG emitted by json_builder.
    """
    with open(workload_json_path, "r") as f:
        wl = json.load(f)

    ops = []
    # The unified workload schema has op_templates with dimensions.
    templates = wl.get("op_templates", {})
    for name, tpl in templates.items():
        if "M" in tpl and "N" in tpl and "K" in tpl:
            ops.append(
                {
                    "op_name": name,
                    "op_type": "matmul",
                    "shape": {"M": tpl["M"], "N": tpl["N"], "K": tpl["K"]},
                    "dtype": tpl.get("dtype", "int8"),
                }
            )
    return ops


def _demo():
    root = Path(__file__).parent.parent
    bridge = LLMCompassOpBridge(str(root / "hardware.json"))

    test_ops = [
        {"op_name": "test_qk", "op_type": "matmul", "shape": {"M": 4096, "N": 4096, "K": 128}, "dtype": "fp16"},
        {"op_name": "test_ffn_up", "op_type": "matmul", "shape": {"M": 4096, "N": 13824, "K": 5120}, "dtype": "int8"},
        {"op_name": "test_softmax", "op_type": "softmax", "shape": {"M": 4096, "N": 4096}, "dtype": "fp16"},
    ]

    for op in test_ops:
        cycles = bridge.estimate(**op)
        print(f"{op['op_name']:20s} ({op['op_type']:10s}): {cycles:,} cycles")


if __name__ == "__main__":
    _demo()
