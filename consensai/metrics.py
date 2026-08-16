"""Aggregate metrics over a list of agent_runner result dicts. Shared by B0
and the Phase 4 independent-agents baseline so per-agent numbers are
computed identically everywhere."""
from __future__ import annotations

import statistics


def summarize_agent_results(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {}
    n_parse_error = sum(r["parse_error"] for r in results)
    n_correct = sum(r["correct"] for r in results)
    coverages = [r["gold_coverage"] for r in results if r["gold_coverage"] is not None]
    return {
        "n": n,
        "accuracy": n_correct / n,
        "parse_error_rate": n_parse_error / n,
        "mean_gold_coverage": statistics.mean(coverages) if coverages else None,
        "mean_latency_s": statistics.mean(r["latency_s"] for r in results),
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_output_tokens": sum(r["output_tokens"] for r in results),
        "total_cost_usd": sum(r["cost_usd"] for r in results),
        "mean_confidence_self_reported": statistics.mean(
            r["confidence_self_reported"] for r in results
        ),
    }
