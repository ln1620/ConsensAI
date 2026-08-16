#!/usr/bin/env python3
"""Reproducible fetch of RAMDocs (Wang et al., COLM 2025) so the raw dataset
doesn't need to live in git — see data/ramdocs/ in .gitignore. Prints a
sha256 so re-fetches can be verified against what the split/stats were
computed from.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import requests

RAW_URL = "https://raw.githubusercontent.com/HanNight/RAMDocs/main/RAMDocs_test.jsonl"
LICENSE_URL = "https://raw.githubusercontent.com/HanNight/RAMDocs/main/LICENSE"
OUT_DIR = Path("data/ramdocs")


def fetch(url: str, out_path: Path) -> None:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_path = OUT_DIR / "RAMDocs_test.jsonl"
    fetch(RAW_URL, data_path)
    fetch(LICENSE_URL, OUT_DIR / "LICENSE")

    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    n_lines = sum(1 for _ in data_path.open())
    print(f"Fetched {data_path} ({n_lines} records)")
    print(f"sha256: {digest}")
    print("Expected (recorded 2026-08-10): "
          "compare against data/ramdocs/STATS.md if this differs — the "
          "upstream dataset may have changed.")


if __name__ == "__main__":
    main()
