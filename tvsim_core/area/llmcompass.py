"""LLMCompass-backed die-area calculator.

This module is deliberately isolated from the rest of ``tvsim_core.area`` so that
TVSim can be imported and used without LLMCompass installed.  The heavy
third-party imports happen lazily inside ``LLMCompassAreaBackend``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


class LLMCompassAreaBackend:
    """Bridge to LLMCompass cost_model area functions.

    The backend adds ``third_party/llmcompass/LLMCompass`` to ``sys.path`` on first
    use (LLMCompass relies on absolute-style imports) and imports the
    ``cost_model`` module lazily.  If LLMCompass is not installed, a clear
    ``RuntimeError`` is raised at estimation time, not at import time.
    """

    def __init__(self) -> None:
        self._compute_fn: Any | None = None
        self._io_fn: Any | None = None

    def _ensure_imports(self) -> None:
        if self._compute_fn is not None:
            return

        root = Path(__file__).resolve().parents[2]
        llmcompass_root = str(root / "third_party/llmcompass" / "LLMCompass")
        if llmcompass_root not in sys.path:
            sys.path.insert(0, llmcompass_root)

        try:
            from cost_model.cost_model import (  # type: ignore[import-untyped]
                calc_compute_chiplet_area_mm2,
                calc_io_die_area_mm2,
            )
        except Exception as exc:
            raise RuntimeError(
                "LLMCompass cost_model is not available. "
                "Install LLMCompass dependencies (torch, scalesim, numpy, pandas) "
                "and ensure third_party/llmcompass/LLMCompass is present."
            ) from exc

        self._compute_fn = calc_compute_chiplet_area_mm2
        self._io_fn = calc_io_die_area_mm2

    def compute_die_area(self, device_cfg: dict[str, Any]) -> tuple[float, dict[str, float], dict[str, float]]:
        """Return (compute_die_mm2, core_breakdown, total_breakdown)."""
        self._ensure_imports()
        return self._compute_fn(device_cfg, verbose=True)

    def io_die_area(self, device_cfg: dict[str, Any]) -> tuple[float, dict[str, float]]:
        """Return (io_die_mm2, io_breakdown)."""
        self._ensure_imports()
        return self._io_fn(device_cfg, verbose=True)
