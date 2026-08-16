#!/usr/bin/env python3
"""Supplementary diagnostic, NOT part of the main B4 result: the frozen
RAMDocs test set is i.i.d. (no natural performance regime-change over the
sequence), so it can't by itself demonstrate whether persistent trust
"locks in" on an agent that later degrades. This runs a controlled,
synthetic scenario to quantify that failure mode directly, using the exact
same TrustStore class and update rule as the real B4 experiment -- no new
model calls, pure simulation.

Scenario: an agent is correct 90% of the time for 100 observations, then
correct only 10% of the time for the next 100 -- a deliberate, dramatic
regime change no real model would necessarily exhibit, chosen to make the
lock-in effect measurable rather than to claim it's realistic.

python scripts/analyze_trust_lock_synthetic.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.trust_store import TrustStore

OUT_PATH = Path("experiments/logs/trust_lock_synthetic_diagnostic.json")


def main() -> None:
    rng = random.Random(42)
    store = TrustStore(["agent_x"])
    trajectory = []

    for i in range(100):
        correct = rng.random() < 0.9
        store.update("agent_x", correct, sequence_id=f"good_{i}")
        trajectory.append({"position": i, "phase": "good_regime", "trust": store.trust("agent_x")})

    regime_change_position = 100
    for i in range(100):
        correct = rng.random() < 0.1
        store.update("agent_x", correct, sequence_id=f"bad_{i}")
        trajectory.append({"position": 100 + i, "phase": "bad_regime", "trust": store.trust("agent_x")})

    # How long after the regime change until trust drops below 0.5 (i.e.
    # until the system would even prefer NOT trusting this agent over
    # trusting it, in a two-way tie)?
    crossed_below_half_at = next(
        (t["position"] for t in trajectory if t["position"] >= regime_change_position and t["trust"] < 0.5),
        None,
    )
    lag_observations = (crossed_below_half_at - regime_change_position) if crossed_below_half_at is not None else None

    trust_at_regime_change = trajectory[regime_change_position - 1]["trust"]
    trust_20_after = trajectory[regime_change_position + 19]["trust"]
    trust_50_after = trajectory[regime_change_position + 49]["trust"]
    trust_final = trajectory[-1]["trust"]
    true_rate_in_bad_regime = 0.1

    result = {
        "scenario": "90% correct for 100 obs, then 10% correct for 100 obs",
        "trust_at_regime_change": trust_at_regime_change,
        "trust_20_observations_after_regime_change": trust_20_after,
        "trust_50_observations_after_regime_change": trust_50_after,
        "trust_at_end_of_bad_regime": trust_final,
        "true_rate_in_bad_regime": true_rate_in_bad_regime,
        "gap_from_true_rate_at_end": trust_final - true_rate_in_bad_regime,
        "observations_needed_for_trust_to_drop_below_0.5": lag_observations,
        "interpretation": (
            "With no decay, trust is still " + f"{trust_final:.3f}" + " (vs. true current rate ~0.10) "
            "after " + (str(lag_observations) if lag_observations is not None else "never") +
            " bad observations were needed to cross 0.5 -- the mechanism visibly lags a real "
            "performance collapse. This is the quantified lock-in failure mode: an agent that "
            "degrades will continue to be OVER-trusted relative to its current true reliability "
            "for a substantial stretch, precisely because 'updated not reset' means every early "
            "good observation permanently outweighs later ones as n grows."
        ),
        "trajectory": trajectory,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "trajectory"}, indent=2))
    print(f"\nFull trajectory written to {OUT_PATH}")


if __name__ == "__main__":
    main()
