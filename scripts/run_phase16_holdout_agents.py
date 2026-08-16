#!/usr/bin/env python3
"""Phase 16 -- generate the three agents' independent claims over the
genuinely untouched `unused_ids` (150 examples, zero prior appearance in
any Phase 1-15 artifact -- see the Phase 16 provenance audit). Reuses
Phase 4's exact frozen call path (`run_agent_on_ids` /
`run_single_agent_on_example`), same seed (42), same models, same prompt,
UNMODIFIED -- only the id list and output path are new. Resumable (skips
already-logged example_ids on rerun).

python scripts/run_phase16_holdout_agents.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.baselines.independent_agents import run_agent_on_ids
from consensai.config import load_config
from consensai.cost_tracker import CostTracker
from consensai.data import load_ramdocs, load_split

LOG_DIR = Path("experiments/logs")


def main() -> None:
    cfg = load_config("configs/phase4_independent.yaml")
    examples = load_ramdocs(cfg.dataset.path)
    examples_by_id = {ex.id: ex for ex in examples}
    split = load_split(cfg.dataset.split_path)
    ids = sorted(split.unused_ids)  # deterministic order, full untouched pool -- no cherry-picking

    tracker = CostTracker(
        ledger_path="experiments/cost_ledger_phase16_holdout.jsonl",
        budget_limit_usd=cfg.cloud.budget_limit_usd,
        confirm_above_fraction_of_remaining=cfg.cloud.confirm_above_fraction_of_remaining,
    )

    for agent in cfg.agents:
        log_path = LOG_DIR / f"phase16_holdout_agent_{agent.id}.jsonl"
        print(f"=== Agent {agent.id} ({agent.model}) -- {len(ids)} holdout examples ===")
        run_agent_on_ids(agent, examples_by_id, ids, cfg.seed, "phase16_holdout", log_path, tracker)

    print("\nDone. Per-agent logs: experiments/logs/phase16_holdout_agent_{agent_a,agent_b,agent_c}.jsonl")


if __name__ == "__main__":
    main()
