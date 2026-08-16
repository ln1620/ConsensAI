#!/usr/bin/env python3
"""Phase 18 -- hash every relevant Phase 1-17 frozen artifact. Run once
BEFORE Phase 18 work starts (mode=before) and once AFTER it completes
(mode=after); the after run diffs against the before snapshot and STOPS
(nonzero exit) if anything unexpected changed. Read-only: never modifies
any historical file.

python scripts/run_phase18_integrity_check.py before
python scripts/run_phase18_integrity_check.py after
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

LOG_DIR = Path("experiments/logs")
FILES_TO_HASH = [
    Path("RESEARCH_PLAN.md"),
    Path("consensai/system.py"),
    Path("consensai/trust_store.py"),
    Path("consensai/baselines/persistent_trust.py"),
    Path("consensai/baselines/majority_vote.py"),
    Path("consensai/clustering.py"),
    Path("data/ramdocs/splits_seed42.json"),
    LOG_DIR / "b1_majority_vote_test.jsonl",
    LOG_DIR / "b4_persistent_trust_test.jsonl",
    LOG_DIR / "b4_persistent_trust_test_summary.json",
    LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    LOG_DIR / "phase4_independent_test_agent_c.jsonl",
    LOG_DIR / "phase5_clustering_test_full.jsonl",
    LOG_DIR / "phase16_holdout_agent_agent_a.jsonl",
    LOG_DIR / "phase16_holdout_agent_agent_b.jsonl",
    LOG_DIR / "phase16_holdout_agent_agent_c.jsonl",
    LOG_DIR / "phase16_independent_holdout.jsonl",
    LOG_DIR / "phase16_independent_holdout_summary.json",
    LOG_DIR / "phase17_b4_reproduction_summary.json",
    LOG_DIR / "phase17_reproducibility_check.json",
    LOG_DIR / "phase17_artifact_integrity_check.json",
]
SNAPSHOT_PATH = LOG_DIR / "phase18_integrity_snapshot_before.json"
RESULT_PATH = LOG_DIR / "phase18_integrity_check_result.json"


def sha256_of(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "before"
    current = {str(p): sha256_of(p) for p in FILES_TO_HASH}

    if mode == "before":
        SNAPSHOT_PATH.write_text(json.dumps(current, indent=2))
        print(f"Hashed {len(current)} files. Snapshot: {SNAPSHOT_PATH}")
        return

    if mode == "after":
        if not SNAPSHOT_PATH.exists():
            sys.exit(f"No before-snapshot found at {SNAPSHOT_PATH} -- run with 'before' first.")
        before = json.loads(SNAPSHOT_PATH.read_text())
        diffs = {p: {"before": before.get(p), "after": current.get(p)} for p in current if before.get(p) != current.get(p)}
        result = {"n_files_checked": len(current), "n_changed": len(diffs), "changed": diffs, "all_unchanged": len(diffs) == 0}
        RESULT_PATH.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        if diffs:
            print(f"\nSTOP: {len(diffs)} frozen file(s) changed unexpectedly during Phase 18.")
            sys.exit(1)
        print(f"\nPASSED: all {len(current)} frozen files unchanged.")
        return

    sys.exit("mode must be 'before' or 'after'")


if __name__ == "__main__":
    main()
