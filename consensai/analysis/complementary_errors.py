"""Does model diversity actually produce complementary errors, or do
different model families just fail on the same examples? This is the
question Phase 4 exists to answer before any consensus mechanism is built
on top of "more agents = better" as an assumption.

Two numbers matter most:
- oracle_at_least_one_correct_rate vs. each individual agent's accuracy:
  if the oracle rate is well above the best individual agent, the agents
  disagree in a way a consensus mechanism could exploit.
- p_b_wrong_given_a_wrong (per pair): close to 1 means correlated
  errors (diversity buys little — matches the "Minority Truth" / correlated
  -error literature in RESEARCH_PLAN.md Section 2); well below 1 means
  more independent failure modes (diversity has something to work with).
"""
from __future__ import annotations

from consensai.evaluation import answer_matches


def claims_agree(claim_a: str, claim_b: str) -> bool:
    return answer_matches(claim_a, claim_b) or answer_matches(claim_b, claim_a)


def build_complementary_error_report(records_by_agent: dict[str, list[dict]]) -> dict:
    agent_ids = list(records_by_agent.keys())
    by_example: dict[str, dict[str, dict]] = {}
    for agent_id, records in records_by_agent.items():
        for r in records:
            by_example.setdefault(r["example_id"], {})[agent_id] = r

    # Only score examples where every agent actually has a result — partial
    # rows (e.g. a run still in progress) would bias oracle/agreement rates.
    complete = {
        ex_id: agents for ex_id, agents in by_example.items()
        if all(a in agents for a in agent_ids)
    }
    n = len(complete)
    if n == 0:
        return {"n_examples": 0, "note": "no examples with results from all agents yet"}

    oracle_correct = sum(
        1 for agents in complete.values() if any(agents[a]["correct"] for a in agent_ids)
    )
    all_correct = sum(
        1 for agents in complete.values() if all(agents[a]["correct"] for a in agent_ids)
    )
    all_claims_agree = sum(
        1 for agents in complete.values()
        if all(
            claims_agree(agents[agent_ids[i]]["claim"], agents[agent_ids[j]]["claim"])
            for i in range(len(agent_ids)) for j in range(i + 1, len(agent_ids))
        )
    )

    pairwise = {}
    for i, a in enumerate(agent_ids):
        for b in agent_ids[i + 1:]:
            a_wrong_ids = [ex for ex, ag in complete.items() if not ag[a]["correct"]]
            both_wrong = sum(1 for ex in a_wrong_ids if not complete[ex][b]["correct"])
            claim_agreement = sum(
                1 for ag in complete.values() if claims_agree(ag[a]["claim"], ag[b]["claim"])
            )
            pairwise[f"{a}_vs_{b}"] = {
                "n_a_wrong": len(a_wrong_ids),
                "p_b_also_wrong_given_a_wrong": (both_wrong / len(a_wrong_ids)) if a_wrong_ids else None,
                "claim_agreement_rate": claim_agreement / n,
            }

    return {
        "n_examples": n,
        "individual_accuracy": {a: sum(ag[a]["correct"] for ag in complete.values()) / n for a in agent_ids},
        "oracle_at_least_one_correct_rate": oracle_correct / n,
        "all_agents_correct_rate": all_correct / n,
        "all_agents_claim_agreement_rate": all_claims_agree / n,
        "pairwise_error_overlap": pairwise,
    }
