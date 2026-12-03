"""P62: complete P1/P2/P4/P8 by three-D-candidate service grid.

The P61 implementation is reused with an expanded P-core list and a separate
output, leaving the original P61 evidence and default entry point unchanged.
"""
from __future__ import annotations

from model_validation.runners.tvsim2_qwen35 import run_qwen35_pcore_dtree_qos_pareto as base

OUTPUT = base.ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_pcore_dtree_qos_pareto_full/qwen35_pcore_dtree_qos_pareto_full_v1.json"


def main() -> None:
    base.P_COUNTS = (1, 2, 4, 8)
    base.OUTPUT = OUTPUT
    base.main()


if __name__ == "__main__":
    main()
