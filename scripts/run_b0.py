#!/usr/bin/env python3
"""python scripts/run_b0.py --config configs/baselines/b0.yaml --split calibration --limit 8
python scripts/run_b0.py --config configs/baselines/b0.yaml --split test

Always validate on `calibration` (small `--limit`) before running `test` —
the test split stays untouched by development/debugging by convention, even
though B0 has no parameters that could leak from it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.baselines.b0 import run_b0, summarize
from consensai.config import load_config
from consensai.cost_tracker import CostTracker
from consensai.data import load_ramdocs, load_split
from consensai.logging_utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/b0.yaml")
    parser.add_argument("--split", choices=["calibration", "test"], required=True)
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of examples (smoke tests).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.method != "b0":
        sys.exit(f"{args.config} has method={cfg.method!r}, expected 'b0'.")

    examples = load_ramdocs(cfg.dataset.path)
    examples_by_id = {ex.id: ex for ex in examples}
    split = load_split(cfg.dataset.split_path)
    ids = split.calibration_ids if args.split == "calibration" else split.test_ids
    if args.limit:
        ids = ids[: args.limit]

    run_name = f"{cfg.experiment_name}_{args.split}" + (f"_n{args.limit}" if args.limit else "")
    log_path = Path(cfg.logging.log_dir) / f"{run_name}.jsonl"

    # Resume rather than refuse: a transient Ollama timeout mid-run (seen in
    # practice at call 89/250) shouldn't discard already-completed, already
    # -paid-for (in wall-clock time) results. Each completed example_id is
    # skipped; anything not yet done is run and appended.
    done_records = read_jsonl(log_path) if log_path.exists() else []
    done_ids = {r["example_id"] for r in done_records}
    remaining_ids = [i for i in ids if i not in done_ids]
    if done_ids:
        print(f"Resuming {log_path}: {len(done_ids)} already done, {len(remaining_ids)} remaining.")

    tracker = CostTracker(
        budget_limit_usd=cfg.cloud.budget_limit_usd,
        confirm_above_fraction_of_remaining=cfg.cloud.confirm_above_fraction_of_remaining,
    )

    print(f"Running B0 on {len(remaining_ids)} {args.split} examples with model={cfg.agents[0].model}")
    new_results = run_b0(cfg, examples_by_id, remaining_ids, log_path, tracker) if remaining_ids else []
    results = done_records + new_results
    summary = summarize(results)

    summary_path = Path(cfg.logging.log_dir) / f"{run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n=== Summary ({args.split}, n={summary['n']}) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nLog: {log_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
