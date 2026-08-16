"""B0 — single-agent RAG. All of an example's documents are pooled into one
prompt; one model call produces one claim. The floor every other baseline
and the proposed mechanism has to beat."""
from __future__ import annotations

from pathlib import Path

from consensai.agent_runner import run_single_agent_on_example
from consensai.config import ExperimentConfig
from consensai.cost_tracker import CostTracker
from consensai.data import RamDocsExample
from consensai.logging_utils import append_jsonl
from consensai.metrics import summarize_agent_results

summarize = summarize_agent_results  # kept as an alias — existing call sites use b0.summarize


def run_b0_on_example(
    example: RamDocsExample, model: str, seed: int, experiment_name: str, tracker: CostTracker
) -> dict:
    return run_single_agent_on_example(example, "solo", model, seed, experiment_name, tracker)


def run_b0(
    cfg: ExperimentConfig,
    examples_by_id: dict[str, RamDocsExample],
    ids: list[str],
    log_path: str | Path,
    tracker: CostTracker,
) -> list[dict]:
    model = cfg.agents[0].model
    results = []
    for i, ex_id in enumerate(ids, 1):
        record = run_b0_on_example(
            examples_by_id[ex_id], model, cfg.seed, cfg.experiment_name, tracker
        )
        append_jsonl(log_path, record)
        results.append(record)
        print(
            f"[{i}/{len(ids)}] {ex_id}  correct={record['correct']}  "
            f"parse_error={record['parse_error']}  latency={record['latency_s']:.1f}s  "
            f"claim={record['claim']!r}"
        )
    return results
