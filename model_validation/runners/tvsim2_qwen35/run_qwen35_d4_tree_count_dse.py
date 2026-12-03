"""P58: run the shared full-Lout tree-count DSE with D4."""
from pathlib import Path

from model_validation.runners.tvsim2_qwen35.run_qwen35_dtree_count_dse import run_dse

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "model_validation/evidence/tvsim2_qwen35/qwen35_d4_tree_count_dse/qwen35_d4_tree_count_dse_v1.json"
ANCHOR_DIR = OUTPUT.parent / "anchors"


def main() -> None:
    run_dse("d4", OUTPUT, ANCHOR_DIR)


if __name__ == "__main__":
    main()
