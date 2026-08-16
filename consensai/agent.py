"""The structured agent call — B0 uses this with all documents pooled and
no `action` field; Phase 4 reuses the same schema/parser per-partition and
adds `action` (SUPPORT/CHALLENGE/ABSTAIN). Keeping one schema now avoids a
rewrite when Phase 4 starts.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from consensai.data import Document

B0_PROMPT_TEMPLATE = """You are answering a question using a pool of retrieved documents. \
Some documents may be correct, some may contain misinformation (a plausible but wrong answer), \
and some may be irrelevant noise. Decide the best-supported answer.

Question: {question}

Documents:
{documents_block}

Respond with ONLY a JSON object (no other text) with these fields:
- "claim": the answer itself, as short as possible — a name, number, date, \
or a few words. Not a sentence. Do not restate the question or describe \
what the answer represents (e.g. answer "Film", not "The medium is a film").
- "evidence": a list of document indices (integers) that support your claim
- "reasoning": 1-3 sentences explaining your choice
- "confidence": an integer from 1 (guessing) to 10 (certain)
"""


def format_documents_block(documents: list[Document]) -> str:
    lines = []
    for i, doc in enumerate(documents):
        lines.append(f"[{i}] {doc.text}")
    return "\n\n".join(lines)


def build_b0_prompt(question: str, documents: list[Document]) -> str:
    return B0_PROMPT_TEMPLATE.format(
        question=question, documents_block=format_documents_block(documents)
    )


@dataclass
class AgentOutput:
    claim: str
    evidence: list[int]
    reasoning: str
    confidence: int
    action: str | None = None  # unused until Phase 4/10
    parse_error: bool = False
    raw_text: str = field(default="", repr=False)


def _extract_json_object(text: str) -> dict | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _regex_field_fallback(text: str) -> dict:
    """Last-resort tier for output that's JSON-ish but not valid JSON — e.g.
    an unquoted or unescaped-newline value in one field shouldn't sink the
    whole record when the fields we actually score on (claim, confidence,
    evidence) are still individually extractable. Used only when strict and
    brace-scoped json.loads both fail (see parse_agent_output)."""
    obj: dict = {}
    m = re.search(r'"claim"\s*:\s*"([^"]*)"', text)
    if m:
        obj["claim"] = m.group(1)
    m = re.search(r'"confidence"\s*:\s*(\d+)', text)
    if m:
        obj["confidence"] = int(m.group(1))
    m = re.search(r'"evidence"\s*:\s*\[([^\]]*)\]', text)
    if m:
        obj["evidence"] = [int(n) for n in re.findall(r"\d+", m.group(1))]
    m = re.search(r'"reasoning"\s*:\s*"(.*?)"\s*[,}]', text, re.DOTALL)
    if m:
        obj["reasoning"] = m.group(1)
    return obj


def parse_agent_output(raw_text: str) -> AgentOutput:
    obj = _extract_json_object(raw_text)
    if obj is None:
        obj = _regex_field_fallback(raw_text)
    if not obj or "claim" not in obj:
        return AgentOutput(
            claim="", evidence=[], reasoning="", confidence=0,
            parse_error=True, raw_text=raw_text,
        )

    claim = str(obj.get("claim", obj.get("answer", ""))).strip()
    evidence = obj.get("evidence", obj.get("cited_documents", []))
    if not isinstance(evidence, list):
        evidence = []
    evidence = [e for e in evidence if isinstance(e, int)]
    reasoning = str(obj.get("reasoning", "")).strip()

    confidence_raw = obj.get("confidence", 0)
    try:
        confidence = int(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0
    confidence = max(0, min(10, confidence))

    # An empty claim is a valid model choice (e.g. "I don't know", often
    # paired with low confidence) — NOT a parse failure. Keep the two
    # distinct: parse_error means the JSON itself was unusable, which is a
    # pipeline/prompt problem; an empty claim is a modeling outcome that
    # evaluate_single_answer already scores as incorrect on its own.
    return AgentOutput(
        claim=claim, evidence=evidence, reasoning=reasoning,
        confidence=confidence, parse_error=False, raw_text=raw_text,
    )
