#!/usr/bin/env python3
"""Phase 15 -- synthetic regime-change benchmark, stationary stability
benchmark, and a CLEARLY LABELED synthetic regime-change replay over the
real 250-example claim/cluster sequence. No gold gets near the estimators
themselves; gold (per-agent correctness) is consulted only to construct
the synthetic correctness sequences below and, in the replay, to evaluate
b4_claim after the fact -- exactly the Phase 9/13 discipline.

Hyperparameters (decay, window) are ILLUSTRATIVE points matched to the
same four nominal memory horizons (~10/25/50/100 observations), NOT fit to
any accuracy number -- see the Phase 15 report Section 3 for why no
legitimate independent calibration set exists to fit them against.

python scripts/analyze_trust_regime_change.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.adaptive_trust import DecayedTrustStore, WindowedTrustStore
from consensai.baselines.persistent_trust import compute_b4_decision
from consensai.logging_utils import read_jsonl
from consensai.trust_store import TrustStore

LOG_DIR = Path("experiments/logs")
OUT_PATH = LOG_DIR / "phase15_regime_change_diagnostic.json"

HORIZONS = [10, 25, 50, 100]
DECAYS = {h: round(1 - 1 / h, 4) for h in HORIZONS}      # {10: 0.9, 25: 0.96, 50: 0.98, 100: 0.99}
WINDOWS = {h: h for h in HORIZONS}

CANDIDATES = (
    [("b4_control", None, lambda ids: TrustStore(ids))]
    + [(f"decayed_h{h}", h, lambda ids, d=DECAYS[h]: DecayedTrustStore(ids, decay=d)) for h in HORIZONS]
    + [(f"windowed_h{h}", h, lambda ids, w=WINDOWS[h]: WindowedTrustStore(ids, window=w)) for h in HORIZONS]
)

CHECKPOINTS_INTO_REGIME2 = [10, 25, 50, 75, 100]


# ---------------------------------------------------------------------
# Section 4: synthetic regime-change benchmark (exact Phase 9 replica,
# plus the reverse direction)
# ---------------------------------------------------------------------

def run_regime_change(make_store, p1: float, p2: float, seed: int = 42) -> dict:
    rng = random.Random(seed)
    store = make_store(["agent_x"])
    trajectory = []
    for i in range(100):
        correct = rng.random() < p1
        store.update("agent_x", correct, sequence_id=f"regime1_{i}")
        trajectory.append({"position": i, "phase": "regime1", "trust": store.trust("agent_x")})
    for i in range(100):
        correct = rng.random() < p2
        store.update("agent_x", correct, sequence_id=f"regime2_{i}")
        trajectory.append({"position": 100 + i, "phase": "regime2", "trust": store.trust("agent_x")})

    trust_end_regime1 = trajectory[99]["trust"]
    checkpoints = {f"after_{k}_obs_into_regime2": trajectory[100 + k - 1]["trust"] for k in CHECKPOINTS_INTO_REGIME2}

    crossing = None
    threshold = 0.5
    for t in trajectory[100:]:
        below = t["trust"] < threshold if p1 > p2 else None
        above = t["trust"] > threshold if p2 > p1 else None
        crossed = below if p1 > p2 else above
        if crossed:
            crossing = t["position"] - 100 + 1  # observations into regime2, 1-indexed
            break

    return {
        "trust_end_of_regime1": trust_end_regime1,
        "checkpoints_into_regime2": checkpoints,
        "observations_into_regime2_to_cross_0.5": crossing,
        "trust_end_of_regime2": trajectory[-1]["trust"],
        "trajectory": trajectory,
    }


def synthetic_benchmark() -> dict:
    results = {"forward_90_to_10": {}, "reverse_10_to_90": {}}
    for name, horizon, make in CANDIDATES:
        entry_fwd = run_regime_change(make, 0.9, 0.1)
        entry_rev = run_regime_change(make, 0.1, 0.9)
        for target, entry in [(results["forward_90_to_10"], entry_fwd), (results["reverse_10_to_90"], entry_rev)]:
            target[name] = {"horizon": horizon, **{k: v for k, v in entry.items() if k != "trajectory"}}
            target[name]["trajectory"] = entry["trajectory"]
    return results


# ---------------------------------------------------------------------
# Section 5: stationary stability benchmark. Deterministic exact-rate
# sequences (no rng): for rate r and n observations, outcome[i] is True
# iff floor((i+1)*k/n) > floor(i*k/n) where k = round(r*n) -- spreads
# exactly k Trues as evenly as possible across n slots (Bresenham-style),
# so the empirical rate is exact and evenly distributed, not clumped.
# ---------------------------------------------------------------------

def exact_rate_sequence(rate: float, n: int) -> list[bool]:
    k = round(rate * n)
    seq = []
    for i in range(n):
        seq.append((((i + 1) * k) // n) > ((i * k) // n))
    assert sum(seq) == k
    return seq


def run_stability(make_store, rate: float, n: int = 200) -> dict:
    store = make_store(["agent_y"])
    seq = exact_rate_sequence(rate, n)
    trajectory = []
    for i, correct in enumerate(seq):
        store.update("agent_y", correct, sequence_id=f"stat_{i}")
        trajectory.append(store.trust("agent_y"))

    mean_trust = sum(trajectory) / n
    variance = sum((t - mean_trust) ** 2 for t in trajectory) / n
    max_deviation = max(abs(t - rate) for t in trajectory)
    crossings = sum(1 for a, b in zip(trajectory, trajectory[1:]) if (a - 0.5) * (b - 0.5) < 0)

    return {
        "true_rate": rate, "n": n,
        "mean_trust": mean_trust, "final_trust": trajectory[-1], "variance": variance,
        "max_deviation_from_true_rate": max_deviation, "n_0.5_crossings": crossings,
    }


def stability_benchmark() -> dict:
    results = {}
    for rate in [0.9, 0.8, 0.7, 0.5]:
        results[f"rate_{rate}"] = {
            name: {"horizon": horizon, **run_stability(make, rate)}
            for name, horizon, make in CANDIDATES
        }
    return results


# ---------------------------------------------------------------------
# Section 9: CLEARLY LABELED synthetic regime-change replay on the real
# 250-example claim/cluster sequence. NOT a real-world evaluation -- the
# real i.i.d.-like test set has no genuine regime change, so one agent's
# correctness sequence is artificially transformed to simulate one, and
# decisions are recomputed with B4's own unchanged compute_b4_decision so
# ONLY the trust estimator differs.
# ---------------------------------------------------------------------

AGENT_IDS = ["agent_a", "agent_b", "agent_c"]
INJECTED_AGENT = "agent_b"  # Qwen -- the strongest individual agent, so the effect of a regime change is visible
FLIP_AT_FRACTION = 0.5      # flip correctness for the injected agent starting at the sequence midpoint


def real_data_replay() -> dict:
    phase4 = {
        a: {r["example_id"]: r for r in read_jsonl(LOG_DIR / f"phase4_independent_test_agent_{a[-1]}.jsonl")}
        for a in AGENT_IDS
    }
    phase5 = {r["example_id"]: r for r in read_jsonl(LOG_DIR / "phase5_clustering_test_full.jsonl")}
    example_ids = sorted(phase5.keys())
    n = len(example_ids)
    flip_at = int(n * FLIP_AT_FRACTION)

    # Synthetic correctness for the injected agent: good (its real
    # correctness) for the first half, then DELIBERATELY INVERTED
    # (correct <-> incorrect) for the second half, to simulate a regime
    # change on top of otherwise-real, otherwise-i.i.d. data.
    synthetic_correct = {}
    for pos, ex_id in enumerate(example_ids):
        real = phase4[INJECTED_AGENT][ex_id]["correct"]
        synthetic_correct[ex_id] = real if pos < flip_at else (not real)

    results = {}
    for name, horizon, make in CANDIDATES:
        store = make(AGENT_IDS)
        records = []
        for pos, ex_id in enumerate(example_ids):
            trust_before = store.snapshot()
            claims = {a: phase4[a][ex_id]["claim"] for a in AGENT_IDS}
            clusters = phase5[ex_id]["clusters"]
            decision = compute_b4_decision(ex_id, claims, trust_before, clusters)

            per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in AGENT_IDS}
            per_agent_correct[INJECTED_AGENT] = synthetic_correct[ex_id]  # only the injected agent is altered

            for a in AGENT_IDS:
                store.update(a, per_agent_correct[a], sequence_id=ex_id)

            records.append({
                "sequence_position": pos, "example_id": ex_id,
                "trust_before_injected_agent": trust_before[INJECTED_AGENT],
                "synthetic_correct_injected_agent": synthetic_correct[ex_id],
                "winning_cluster": decision.winning_cluster,
                "representative_agent": decision.representative_agent,
            })

        trajectory = [r["trust_before_injected_agent"] for r in records]
        results[name] = {
            "horizon": horizon,
            "flip_at_position": flip_at,
            "trust_before_flip_at_position_" + str(flip_at - 1): trajectory[flip_at - 1] if flip_at > 0 else None,
            "trust_at_end": store.trust(INJECTED_AGENT),
            "trust_trajectory_injected_agent": trajectory,
        }
    return {
        "note": (
            "DIAGNOSTIC ONLY -- NOT a real-world evaluation. agent_b's (Qwen) "
            "correctness sequence was artificially inverted starting at position "
            f"{flip_at} of {n} to simulate a regime change on top of real claims/clusters. "
            "Only the trust estimator differs across rows; compute_b4_decision, claims, "
            "and clusters are identical and unmodified."
        ),
        "injected_agent": INJECTED_AGENT, "flip_at_position": flip_at, "n": n,
        "results": results,
    }


def main() -> None:
    out = {
        "methodology_version": "phase15_v1",
        "hyperparameter_note": (
            "decay/window values are illustrative points at four nominal memory "
            "horizons (10/25/50/100 observations), NOT fit to any accuracy number -- "
            "no legitimate independent calibration set exists (see Phase 15 report Section 3)."
        ),
        "decays_by_horizon": DECAYS, "windows_by_horizon": WINDOWS,
        "synthetic_regime_change": synthetic_benchmark(),
        "stationary_stability": stability_benchmark(),
        "real_data_regime_change_replay_LABELED_SYNTHETIC": real_data_replay(),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_PATH}")

    # console summary
    fwd = out["synthetic_regime_change"]["forward_90_to_10"]
    print("\nForward 90%->10% regime change -- trust at end of regime 2 (lower = more responsive):")
    for name in fwd:
        print(f"  {name:20s} {fwd[name]['trust_end_of_regime2']:.4f}  "
              f"(cross-0.5 after {fwd[name]['observations_into_regime2_to_cross_0.5']} obs)")


if __name__ == "__main__":
    main()
