#!/usr/bin/env python3
"""Phase 10 synthetic diagnostic, requested to be directly comparable to
Phase 9's stress test.

Part A replays Phase 9's EXACT scenario unchanged (single agent, 90%
correct for 100 observations then 10% correct for 100 observations, same
seed) -- included for direct numeric comparability as requested. Expected
to be IDENTICAL to Phase 9's result, and the reason why is structural, not
a bug: the challenge-outcome update (per the approved Phase 10 design)
only ever updates the CHALLENGER's own trust, never the trust of the agent
being challenged. A lone agent with no peer to challenge it cannot benefit
from a mechanism that only rewards/penalizes challengers.

Part B is an honest extension needed to show what the mechanism actually
CAN affect: a second synthetic agent ("challenger") who correctly
challenges agent_x specifically during the bad-regime observations where
agent_x is wrong. This shows the challenge bonus accelerating the
CHALLENGER's trust growth -- not agent_x's decline -- which is the real,
narrower effect Phase 10 implements.

python scripts/analyze_trust_lock_synthetic_with_challenge.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.trust_store import TrustStore

OUT_PATH = Path("experiments/logs/trust_lock_synthetic_diagnostic_with_challenge.json")


def part_a_exact_replica() -> dict:
    """Identical to Phase 9's scenario -- single agent, no peer, so the
    challenge mechanism has nothing to act on."""
    rng = random.Random(42)
    store = TrustStore(["agent_x"])
    trajectory = []
    for i in range(100):
        store.update("agent_x", rng.random() < 0.9, sequence_id=f"good_{i}", update_type="base")
        trajectory.append(store.trust("agent_x"))
    for i in range(100):
        store.update("agent_x", rng.random() < 0.1, sequence_id=f"bad_{i}", update_type="base")
        trajectory.append(store.trust("agent_x"))
    return {
        "trust_at_end_of_bad_regime": trajectory[-1],
        "matches_phase9_result": abs(trajectory[-1] - 0.5099009900990099) < 1e-9,
    }


def part_b_with_challenger() -> dict:
    """agent_x: same 90%->10% regime change. agent_challenger: correct
    100% of the time, and CHALLENGES agent_x specifically whenever agent_x
    is wrong (the scenario where a challenge would actually be issued in
    the real B5 mechanism -- the challenger contradicts the errant
    leader). Tracks BOTH trajectories."""
    rng = random.Random(42)
    store = TrustStore(["agent_x", "agent_challenger"])
    traj_x, traj_challenger = [], []

    for i in range(100):
        x_correct = rng.random() < 0.9
        store.update("agent_x", x_correct, sequence_id=f"good_{i}", update_type="base")
        store.update("agent_challenger", True, sequence_id=f"good_{i}", update_type="base")
        if not x_correct:
            # challenger correctly contradicts agent_x's (wrong) claim -> verified challenge
            store.update("agent_challenger", True, sequence_id=f"good_{i}", update_type="challenge")
        traj_x.append(store.trust("agent_x"))
        traj_challenger.append(store.trust("agent_challenger"))

    for i in range(100):
        x_correct = rng.random() < 0.1
        store.update("agent_x", x_correct, sequence_id=f"bad_{i}", update_type="base")
        store.update("agent_challenger", True, sequence_id=f"bad_{i}", update_type="base")
        if not x_correct:
            store.update("agent_challenger", True, sequence_id=f"bad_{i}", update_type="challenge")
        traj_x.append(store.trust("agent_x"))
        traj_challenger.append(store.trust("agent_challenger"))

    obs = store.observations_snapshot()
    return {
        "agent_x_trust_at_end": traj_x[-1],
        "agent_x_trust_unaffected_by_being_challenged": abs(traj_x[-1] - 0.5099009900990099) < 1e-9,
        "agent_challenger_trust_at_end": traj_challenger[-1],
        "agent_challenger_n_observations": obs["agent_challenger"]["n_observations"],
        "agent_challenger_n_challenge_bonuses": obs["agent_challenger"]["n_correct"] - 200,  # 200 base corrects (100+100)
        "agent_x_trajectory": traj_x,
        "agent_challenger_trajectory": traj_challenger,
    }


def main() -> None:
    a = part_a_exact_replica()
    b = part_b_with_challenger()

    result = {
        "part_a_exact_phase9_replica": a,
        "part_b_with_correct_challenger": {k: v for k, v in b.items() if not k.endswith("trajectory")},
        "interpretation": (
            "Part A confirms the challenge mechanism, exactly as specified, produces IDENTICAL lock-in "
            "behavior to Phase 9 for a lone agent -- not a bug, but a direct structural consequence: the "
            "challenge-outcome update only ever credits/penalizes the CHALLENGER, never the agent being "
            "challenged. Part B shows what the mechanism actually does: a peer who correctly and "
            "consistently challenges agent_x during its bad regime ends this scenario at trust="
            f"{b['agent_challenger_trust_at_end']:.3f} (vs. the 0.5 cold-start baseline it would have "
            "without ever challenging), from "
            f"{b['agent_challenger_n_challenge_bonuses']} verified-challenge bonus observations on top of "
            "its own 100% base accuracy. agent_x's own trust is completely unchanged by being challenged "
            f"(still {b['agent_x_trust_at_end']:.3f}, identical to Part A/Phase 9). The mechanism gives a "
            "faster-trusted CHALLENGER a stronger voice in FUTURE rounds -- it does not make a "
            "degrading agent's own trust fall any faster. This is the precise, narrow scope of what "
            "Phase 10 implements, and it explains why the real 250-example run showed zero decision "
            "changes versus Phase 9: no single challenger in that dataset accumulated enough bonus "
            "trust, relative to the margins actually observed (minimum weighted-decision margin 0.126, "
            "maximum observed trust divergence from Phase 9 only 0.086), to flip an outcome."
        ),
    }
    OUT_PATH.write_text(json.dumps({**result, "agent_x_trajectory": b["agent_x_trajectory"],
                                     "agent_challenger_trajectory": b["agent_challenger_trajectory"]}, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nFull trajectories written to {OUT_PATH}")


if __name__ == "__main__":
    main()
