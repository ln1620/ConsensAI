"""Phase 4 — three independent agents (different model families), each
seeing the SAME pooled-document prompt for the SAME questions. No
partitioning, no debate, no trust, no stopping controller — deliberately
holding retrieval constant so any accuracy difference between agents is
attributable to the model, not to what documents it happened to see. That
isolation is what Section "does model diversity help" analysis depends on.
"""
from __future__ import annotations

from pathlib import Path

from consensai.agent_runner import run_single_agent_on_example
from consensai.config import AgentConfig
from consensai.cost_tracker import CostTracker
from consensai.data import RamDocsExample
from consensai.logging_utils import append_jsonl, read_jsonl


def run_agent_on_ids(
    agent: AgentConfig,
    examples_by_id: dict[str, RamDocsExample],
    ids: list[str],
    seed: int,
    experiment_name: str,
    log_path: str | Path,
    tracker: CostTracker,
) -> list[dict]:
    log_path = Path(log_path)
    done = read_jsonl(log_path) if log_path.exists() else []
    done_ids = {r["example_id"] for r in done}
    remaining = [i for i in ids if i not in done_ids]
    if done_ids:
        print(f"  [{agent.id}] resuming {log_path.name}: {len(done_ids)} done, {len(remaining)} remaining")

    new_results = []
    for i, ex_id in enumerate(remaining, 1):
        record = run_single_agent_on_example(
            examples_by_id[ex_id], agent.id, agent.model, seed, experiment_name, tracker
        )
        append_jsonl(log_path, record)
        new_results.append(record)
        print(
            f"  [{agent.id}/{agent.model}] [{i}/{len(remaining)}] {ex_id}  "
            f"correct={record['correct']}  latency={record['latency_s']:.1f}s  "
            f"claim={record['claim']!r}"
        )
    return done + new_results
