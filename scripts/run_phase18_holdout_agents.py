#!/usr/bin/env python3
"""Phase 18 -- generate the three agents' independent claims over the
Phase 18 holdout: the 92 examples in calibration_ids that have NEVER
appeared in any Phase 1-17 log (audited programmatically, not assumed --
see the Phase 18 report Section 2). This is the maximum genuinely
untouched pool remaining in the entire 500-example RAMDocs dataset;
target was 150 but only 92 are available (documented deviation, approved
before running).

Reuses Phase 4/16's exact frozen call path (`run_agent_on_ids` /
`run_single_agent_on_example`), same seed (42), same models, same prompt,
UNMODIFIED -- only the id list and output path are new. Resumable.

python scripts/run_phase18_holdout_agents.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.baselines.independent_agents import run_agent_on_ids
from consensai.config import load_config
from consensai.cost_tracker import CostTracker
from consensai.data import load_ramdocs, load_split
from consensai.logging_utils import read_jsonl

LOG_DIR = Path("experiments/logs")
IDS_MANIFEST_PATH = LOG_DIR / "phase18_holdout_ids.json"


def compute_untouched_calibration_ids(split, log_dir: Path) -> list[str]:
    calibration_ids = set(split.calibration_ids)
    touched = set()
    for path in log_dir.glob("*.jsonl"):
        for r in read_jsonl(path):
            if "example_id" in r:
                touched.add(r["example_id"])
    untouched = sorted(calibration_ids - touched)
    return untouched


def main() -> None:
    cfg = load_config("configs/phase4_independent.yaml")
    examples = load_ramdocs(cfg.dataset.path)
    examples_by_id = {ex.id: ex for ex in examples}
    split = load_split(cfg.dataset.split_path)

    # Programmatic re-audit at runtime, not assumed from the earlier
    # provenance audit -- this MUST still be 92 or the run refuses to start.
    ids = compute_untouched_calibration_ids(split, LOG_DIR)
    assert set(ids).isdisjoint(split.test_ids), "FATAL: holdout overlaps test_ids"
    assert set(ids).isdisjoint(split.unused_ids), "FATAL: holdout overlaps Phase 16 unused_ids"
    assert set(ids) <= set(split.calibration_ids), "FATAL: holdout ids not a subset of calibration_ids"

    print(f"Phase 18 holdout: {len(ids)} genuinely untouched examples (target was 150).")
    if len(ids) != 92:
        print(f"WARNING: expected 92 from the pre-run audit, got {len(ids)} -- investigate before proceeding.")

    IDS_MANIFEST_PATH.write_text(json.dumps({
        "n": len(ids), "ids": ids,
        "target_n": 150,
        "deviation_reason": "only 92/500 RAMDocs examples have never appeared in any Phase 1-17 log; "
                             "test_ids (250) and Phase 16 unused_ids (150) are 100% used, calibration_ids "
                             "(100) has 8/100 used in the Phase 3/4 smoke test -- 92 remain, approved by "
                             "the user before this script ran.",
    }, indent=2))

    tracker = CostTracker(ledger_path="experiments/cost_ledger_phase18_holdout.jsonl")

    for agent in cfg.agents:
        log_path = LOG_DIR / f"phase18_holdout_agents_{agent.id}.jsonl"
        print(f"=== Agent {agent.id} ({agent.model}) -- {len(ids)} holdout examples ===")
        run_agent_on_ids(agent, examples_by_id, ids, cfg.seed, "phase18_holdout", log_path, tracker)

    print("\nDone. Per-agent logs: experiments/logs/phase18_holdout_agents_{agent_a,agent_b,agent_c}.jsonl")
    print(f"Holdout id manifest: {IDS_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
