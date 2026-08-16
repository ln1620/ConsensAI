"""Captures everything needed to reproduce a run: config snapshot, package
versions, git commit, hardware, seed. Written once per experiment as
experiments/<name>/manifest.json — see RESEARCH_PLAN.md Section 15.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path


@dataclass
class Manifest:
    experiment_name: str
    config_path: str
    config_snapshot: dict
    seed: int
    python_version: str
    platform: str
    git_commit: str | None
    package_versions: dict[str, str]
    created_at: str


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return None  # no commits yet, or not a git repo — not fatal


def _package_versions(names: list[str]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def write_manifest(
    experiment_name: str,
    config_path: str,
    config_raw: dict,
    seed: int,
    output_dir: str | Path,
) -> Path:
    from datetime import datetime, timezone

    manifest = Manifest(
        experiment_name=experiment_name,
        config_path=str(config_path),
        config_snapshot=config_raw,
        seed=seed,
        python_version=sys.version,
        platform=platform.platform(),
        git_commit=_git_commit(),
        package_versions=_package_versions(
            ["pyyaml", "requests", "jsonlines", "torch", "transformers", "sentence-transformers"]
        ),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(asdict(manifest), indent=2))
    return path
