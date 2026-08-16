#!/usr/bin/env python3
"""Phase 4: python scripts/run_independent_agents.py --config configs/phase4_independent.yaml --split calibration --limit 8
python scripts/run_independent_agents.py --config configs/phase4_independent.yaml --split test [--only agent_b]

Runs each configured agent (independently, same pooled-document prompt, same
questions) over a split, one agent fully at a time (not interleaved) to keep
only one model resident in Ollama at once on 16GB RAM. Writes one log file
per agent plus a combined complementary-error report.

`--only agent_id` runs a single agent — used to add one new model without
re-running everyone, or to resume a specific agent after an interruption.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.analysis.complementary_errors import build_complementary_error_report
from consensai.baselines.independent_agents import run_agent_on_ids
from consensai.config import load_config
from consensai.cost_tracker import CostTracker
from consensai.data import load_ramdocs, load_split
from consensai.logging_utils import read_jsonl
from consensai.metrics import summarize_agent_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase4_independent.yaml")
    parser.add_argument("--split", choices=["calibration", "test"], required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default=None, help="Run only this agent id.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.method != "independent":
        sys.exit(f"{args.config} has method={cfg.method!r}, expected 'independent'.")

    examples = load_ramdocs(cfg.dataset.path)
    examples_by_id = {ex.id: ex for ex in examples}
    split = load_split(cfg.dataset.split_path)
    ids = split.calibration_ids if args.split == "calibration" else split.test_ids
    if args.limit:
        ids = ids[: args.limit]

    agents = [a for a in cfg.agents if a.id == args.only] if args.only else cfg.agents
    if args.only and not agents:
        sys.exit(f"No agent with id={args.only!r} in {args.config}")

    tracker = CostTracker(
        budget_limit_usd=cfg.cloud.budget_limit_usd,
        confirm_above_fraction_of_remaining=cfg.cloud.confirm_above_fraction_of_remaining,
    )

    run_tag = f"{cfg.experiment_name}_{args.split}" + (f"_n{args.limit}" if args.limit else "")
    records_by_agent = {}
    for agent in agents:
        log_path = Path(cfg.logging.log_dir) / f"{run_tag}_{agent.id}.jsonl"
        print(f"=== Agent {agent.id} ({agent.model}) — {len(ids)} {args.split} examples ===")
        records_by_agent[agent.id] = run_agent_on_ids(
            agent, examples_by_id, ids, cfg.seed, cfg.experiment_name, log_path, tracker
        )

    # For the report, include every configured agent's log even if this
    # invocation only ran one of them (--only), so re-running a single
    # agent still produces an up-to-date combined report.
    full_records_by_agent = dict(records_by_agent)
    for agent in cfg.agents:
        if agent.id not in full_records_by_agent:
            log_path = Path(cfg.logging.log_dir) / f"{run_tag}_{agent.id}.jsonl"
            if log_path.exists():
                full_records_by_agent[agent.id] = read_jsonl(log_path)

    print(f"\n=== Per-agent summaries ({args.split}, n={len(ids)}) ===")
    per_agent_summary = {}
    for agent_id, records in full_records_by_agent.items():
        summary = summarize_agent_results(records)
        per_agent_summary[agent_id] = summary
        print(f"  {agent_id}: {summary}")

    report = {
        "per_agent_summary": per_agent_summary,
        "complementary_errors": build_complementary_error_report(full_records_by_agent),
    }
    report_path = Path(cfg.logging.log_dir) / f"{run_tag}_phase4_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nComplementary-error report: {report_path}")
    print(json.dumps(report["complementary_errors"], indent=2))


if __name__ == "__main__":
    main()
