#!/usr/bin/env python3
"""Freeze validation inputs into a reproducible hash manifest.

The manifest deliberately excludes caches and build products. It records source
files, frozen evidence, configuration profiles, tests and the environment
lockfile needed to audit the TVSim_tool working snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "model_validation" / "evidence" / "shared" / "evidence_manifest.json"
DEFAULT_CHECKSUMS = ROOT / "model_validation" / "evidence" / "shared" / "evidence_manifest.sha256"

INCLUDE_FILES = (
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "published paper/TVSim: An event-driven simulator for text-to-video diffusion transformer.pdf",
)
INCLUDE_DIRS = (
    "tvsim_core/inputs",
    "model_validation/evidence",
    "model_validation/reference_data",
    "model_validation/cacti_calibration",
    "model_validation/runners",
    "simulator_tests",
)
EXCLUDE_NAMES = {
    "evidence_manifest.json",
    "evidence_manifest.sha256",
}
EXCLUDE_SUFFIXES = {".pyc", ".aux", ".log", ".out", ".spl", ".fls", ".fdb_latexmk", ".blg"}


def _included(path: Path) -> bool:
    if not path.is_file() or path.name in EXCLUDE_NAMES or path.suffix in EXCLUDE_SUFFIXES:
        return False
    return "__pycache__" not in path.parts and ".pytest_cache" not in path.parts and ".build" not in path.parts


def collect_paths() -> list[Path]:
    paths: set[Path] = set()
    for relative in INCLUDE_FILES:
        candidate = ROOT / relative
        if _included(candidate):
            paths.add(candidate)
    for relative in INCLUDE_DIRS:
        directory = ROOT / relative
        if directory.is_dir():
            paths.update(path for path in directory.rglob("*") if _included(path))
    return sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest() -> dict[str, object]:
    entries = []
    for path in collect_paths():
        relative = path.relative_to(ROOT).as_posix()
        entries.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    return {
        "manifest_format": "tvsim-tool-evidence-manifest-v1",
        "repository_root_scope": "TVSim_tool working snapshot",
        "exclusions": ["caches", "__pycache__", "pytest cache", "LaTeX auxiliaries"],
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    args = parser.parse_args()
    manifest = build_manifest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    checksum_lines = [
        f"{entry['sha256']}  {entry['path']}" for entry in manifest["entries"]
    ]
    args.checksums.parent.mkdir(parents=True, exist_ok=True)
    args.checksums.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(checksum_lines)} entries to {args.output}")
    print(f"wrote checksums to {args.checksums}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
