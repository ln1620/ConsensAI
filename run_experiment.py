#!/usr/bin/env python3
"""Entry point for every experiment: `python run_experiment.py --config configs/core.yaml`

Phase 1 scope only: load + validate config, set the seed, create the
experiment's output directory, write the reproducibility manifest, sanity
check that configured Ollama models are actually pulled. The agent /
retrieval / consensus pipeline itself lands in later phases — this script
grows into their entry point rather than being replaced.
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import yaml

from consensai.config import load_config
from consensai.cost_tracker import CostTracker
from consensai.data import load_split
from consensai.repro import write_manifest


def check_ollama_models(model_names: list[str]) -> list[str]:
    """Returns the subset of model_names NOT currently pulled."""
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True)
    except FileNotFoundError:
        print("WARNING: `ollama` not found on PATH — cannot verify local models.")
        return []
    pulled = {line.split()[0] for line in out.stdout.splitlines()[1:] if line.strip()}
    return [m for m in model_names if m not in pulled]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a ConsensAI experiment.")
    parser.add_argument("--config", required=True, help="Path to a YAML config, e.g. configs/core.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        sys.exit(f"Config not found: {config_path}")

    cfg = load_config(config_path)
    random.seed(cfg.seed)

    print(f"=== ConsensAI experiment: {cfg.experiment_name} ===")
    print(f"Agents: {[(a.id, a.provider, a.model) for a in cfg.agents]}")
    print(f"Max rounds: {cfg.rounds.max_rounds}  |  Stopping: {cfg.rounds.stopping.mode}")

    local_models = [a.model for a in cfg.agents if a.provider == "ollama"]
    missing = check_ollama_models(local_models)
    if missing:
        print(f"WARNING: not yet pulled locally: {missing}")
        print(f"  Run: {' && '.join(f'ollama pull {m}' for m in missing)}")

    dataset_path = Path(cfg.dataset.path)
    if not dataset_path.exists():
        print(f"NOTE: dataset not found at {dataset_path} — run scripts/fetch_ramdocs.py first.")
    else:
        split_path = Path(cfg.dataset.split_path)
        if not split_path.exists():
            print(f"NOTE: split not found at {split_path} — run scripts/inspect_ramdocs.py first.")
        else:
            split = load_split(split_path)
            print(
                f"Dataset: {dataset_path.name} | split seed={split.seed} "
                f"calibration={len(split.calibration_ids)} test={len(split.test_ids)}"
            )

    output_dir = Path("experiments") / cfg.experiment_name
    manifest_path = write_manifest(
        experiment_name=cfg.experiment_name,
        config_path=str(config_path),
        config_raw=yaml.safe_load(config_path.read_text()),
        seed=cfg.seed,
        output_dir=output_dir,
    )
    print(f"Manifest written: {manifest_path}")

    if cfg.cloud.enabled:
        tracker = CostTracker(
            budget_limit_usd=cfg.cloud.budget_limit_usd,
            confirm_above_fraction_of_remaining=cfg.cloud.confirm_above_fraction_of_remaining,
        )
        print(f"Cloud budget: {tracker.summary()}")

    print("Config validated, environment checked, manifest written.")
    print("Next: Phase 3 (single-agent RAG baseline) — see RESEARCH_PLAN.md and TODOs.")


if __name__ == "__main__":
    main()
