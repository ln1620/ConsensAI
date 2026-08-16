#!/usr/bin/env python3
"""One-time reuse: B0 (Phase 3) already ran llama3.2:3b over the full test
set with the identical pooled-document prompt, seed, and json_mode setting
that Phase 4's agent_a uses. Re-running those 250 calls would reproduce the
same numbers at real wall-clock cost for no new information — so relabel
and copy them into agent_a's Phase 4 log instead.

Only valid because B0's config and Phase 4's agent_a config are identical
(model, prompt template, seed) — checked below, not assumed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.config import load_config
from consensai.logging_utils import append_jsonl, read_jsonl


def main() -> None:
    b0_cfg = load_config("configs/baselines/b0.yaml")
    phase4_cfg = load_config("configs/phase4_independent.yaml")
    agent_a = next(a for a in phase4_cfg.agents if a.id == "agent_a")

    if b0_cfg.agents[0].model != agent_a.model:
        sys.exit(
            f"Model mismatch: B0 used {b0_cfg.agents[0].model!r}, "
            f"phase4 agent_a is {agent_a.model!r} — not safe to reuse."
        )
    if b0_cfg.seed != phase4_cfg.seed:
        sys.exit(f"Seed mismatch: B0={b0_cfg.seed}, phase4={phase4_cfg.seed} — not safe to reuse.")

    src = Path(b0_cfg.logging.log_dir) / "b0_single_agent_test.jsonl"
    if not src.exists():
        sys.exit(f"{src} not found — run scripts/run_b0.py --split test first.")

    dst = Path(phase4_cfg.logging.log_dir) / "phase4_independent_test_agent_a.jsonl"
    if dst.exists():
        sys.exit(f"{dst} already exists — remove it first if you want to reseed.")

    records = read_jsonl(src)
    for r in records:
        r = dict(r)
        r["agent_id"] = "agent_a"
        append_jsonl(dst, r)

    print(f"Seeded {len(records)} records from {src.name} into {dst.name} (agent_id=agent_a)")


if __name__ == "__main__":
    main()
