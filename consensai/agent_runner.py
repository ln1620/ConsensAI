"""Shared single-agent call + score + log logic. B0 (Phase 3) and the
independent multi-agent baseline (Phase 4) both go through this — same
prompt template, same parser, same evaluation, same log schema (plus an
`agent_id` field), so results are directly comparable across phases without
re-deriving anything.
"""
from __future__ import annotations

from consensai.agent import build_b0_prompt, parse_agent_output
from consensai.cost_tracker import CostTracker
from consensai.data import RamDocsExample
from consensai.evaluation import evaluate_single_answer
from consensai.ollama_client import generate_json


def run_single_agent_on_example(
    example: RamDocsExample,
    agent_id: str,
    model: str,
    seed: int,
    experiment_name: str,
    tracker: CostTracker,
) -> dict:
    """One agent, one example, all of that example's documents pooled (no
    corpus partitioning here — that's a separate, later mechanism decision;
    Phase 4 deliberately holds retrieval constant so any accuracy
    difference between agents is attributable to the model, not the docs
    it saw)."""
    prompt = build_b0_prompt(example.question, example.documents)
    gen = generate_json(model, prompt, seed=seed)
    output = parse_agent_output(gen["raw_text"])
    scored = evaluate_single_answer(output.claim, example.gold_answers, example.wrong_answers)
    call_cost = tracker.record(
        model=f"ollama:{model}",
        input_tokens=gen["input_tokens"],
        output_tokens=gen["output_tokens"],
        experiment_name=experiment_name,
    )
    return {
        "example_id": example.id,
        "agent_id": agent_id,
        "question": example.question,
        "n_documents_pooled": len(example.documents),
        "document_types": [d.type for d in example.documents],
        "model": model,
        "raw_output": output.raw_text,
        "parse_error": output.parse_error,
        "claim": output.claim,
        "evidence_cited": output.evidence,
        "reasoning": output.reasoning,
        "confidence_self_reported": output.confidence,
        "gold_answers": example.gold_answers,
        "wrong_answers": example.wrong_answers,
        **scored,
        "latency_s": gen["latency_s"],
        "input_tokens": gen["input_tokens"],
        "output_tokens": gen["output_tokens"],
        "cost_usd": call_cost.estimated_cost_usd,
    }
