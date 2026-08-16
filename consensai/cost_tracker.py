"""Tracks every cloud LLM call against a hard budget. Local (Ollama) calls
cost $0 and are logged for volume only, not against the budget.

The ledger persists to disk (JSONL, append-only) so cumulative spend survives
across separate `run_experiment.py` invocations — the budget is a property of
the project, not of a single run.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

# $ per 1M tokens (input, output). Verified against Azure AI Foundry / Google
# AI Studio pricing pages as of 2026-08-10 — re-check before large runs, list
# prices drift.
PRICING_PER_MILLION_TOKENS: dict[str, tuple[float, float]] = {
    "azure:gpt-5-nano": (0.05, 0.40),
    "azure:phi-4-mini": (0.07, 0.23),
    "azure:gpt-4.1": (2.00, 8.00),
    "google:gemini-flash-free-tier": (0.0, 0.0),  # within free-tier RPM/day limits only
    "ollama:*": (0.0, 0.0),
}


class BudgetConfirmationRequired(Exception):
    """Raised instead of silently spending — surfaces to a human before a
    call that could burn a large fraction of what's left."""


@dataclass
class CallRecord:
    timestamp: str
    model: str
    requests: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    experiment_name: str


class CostTracker:
    def __init__(
        self,
        ledger_path: str | Path = "experiments/cost_ledger.jsonl",
        budget_limit_usd: float = 40.0,
        confirm_above_fraction_of_remaining: float = 0.10,
    ):
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_limit_usd = budget_limit_usd
        self.confirm_above_fraction_of_remaining = confirm_above_fraction_of_remaining

    def _price(self, model: str) -> tuple[float, float]:
        if model.startswith("ollama:"):
            return PRICING_PER_MILLION_TOKENS["ollama:*"]
        if model not in PRICING_PER_MILLION_TOKENS:
            raise KeyError(
                f"No pricing entry for '{model}' — add it to "
                "PRICING_PER_MILLION_TOKENS before spending against it."
            )
        return PRICING_PER_MILLION_TOKENS[model]

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        in_price, out_price = self._price(model)
        return (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price

    def cumulative_spend(self) -> float:
        if not self.ledger_path.exists():
            return 0.0
        total = 0.0
        with self.ledger_path.open() as f:
            for line in f:
                total += json.loads(line)["estimated_cost_usd"]
        return total

    def remaining_budget(self) -> float:
        return self.budget_limit_usd - self.cumulative_spend()

    def check_before_call(self, model: str, expected_input_tokens: int, expected_output_tokens: int) -> float:
        """Call before making a cloud request. Returns the estimated cost if
        it's safe to proceed; raises BudgetConfirmationRequired if it isn't —
        callers must not catch-and-proceed silently."""
        estimated = self.estimate_cost(model, expected_input_tokens, expected_output_tokens)
        remaining = self.remaining_budget()
        if estimated > remaining:
            raise BudgetConfirmationRequired(
                f"Estimated cost ${estimated:.4f} exceeds remaining budget "
                f"${remaining:.4f} (limit ${self.budget_limit_usd:.2f})."
            )
        if remaining > 0 and estimated > remaining * self.confirm_above_fraction_of_remaining:
            raise BudgetConfirmationRequired(
                f"Estimated cost ${estimated:.4f} would consume "
                f"{estimated / remaining:.0%} of the ${remaining:.4f} remaining "
                f"budget — confirm with the user before proceeding."
            )
        return estimated

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        experiment_name: str,
        requests: int = 1,
    ) -> CallRecord:
        cost = self.estimate_cost(model, input_tokens, output_tokens)
        record = CallRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model=model,
            requests=requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
            experiment_name=experiment_name,
        )
        with self.ledger_path.open("a") as f:
            f.write(json.dumps(asdict(record)) + "\n")
        return record

    def summary(self) -> dict:
        spend = self.cumulative_spend()
        return {
            "budget_limit_usd": self.budget_limit_usd,
            "cumulative_spend_usd": round(spend, 4),
            "remaining_budget_usd": round(self.budget_limit_usd - spend, 4),
        }
