"""Phase 14 -- diagnostic-only analysis of Phase 12's verification rule.

Nothing in this module changes any decision. Nothing here is wired into
B4, B5, or the Phase 13 loop. Every verdict-producing function here is
gold-blind by construction (takes only Phase 11's numeric document scores)
-- gold is used only in the separate, clearly-labeled evaluation code in
the run script, exactly like every previous phase.

Every function that introduces a NEW parameter beyond Phase 12's existing
ENTAILMENT_FLOOR is flagged in its docstring as an explicit, undefended
choice for exploratory comparison only -- none of these are claimed as
"the" right value.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from consensai.verification import ENTAILMENT_FLOOR

VERIFIED_CHALLENGER = "VERIFIED_CHALLENGER"
VERIFIED_LEADER = "VERIFIED_LEADER"
UNRESOLVED = "UNRESOLVED"


def neutral(entailment: float, contradiction: float) -> float:
    return 1.0 - entailment - contradiction


def is_argmax_entailment(entailment: float, contradiction: float) -> bool:
    n = neutral(entailment, contradiction)
    return entailment > contradiction and entailment > n


@dataclass
class DiagnosticVerdict:
    rule_name: str
    verdict: str
    unresolved_reason: str | None
    supporting_challenger: list[int]
    supporting_leader: list[int]

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _base_supporting(scored_documents: list[dict], floor: float) -> tuple[list[int], list[int]]:
    """The Phase 12 rule, floor parameterized: argmax entailment AND
    entailment >= floor. Reused by every variant below as the starting
    point, since all variants ADD a further requirement, not replace this
    one -- keeping each variant a minimal, describable delta from Phase 12."""
    supporting_c, supporting_l = [], []
    for d in scored_documents:
        if is_argmax_entailment(d["entailment_vs_challenger"], d["contradiction_vs_challenger"]) \
           and d["entailment_vs_challenger"] >= floor:
            supporting_c.append(d["doc_index"])
        if is_argmax_entailment(d["entailment_vs_leader"], d["contradiction_vs_leader"]) \
           and d["entailment_vs_leader"] >= floor:
            supporting_l.append(d["doc_index"])
    return supporting_c, supporting_l


def verify_at_threshold(scored_documents: list[dict], floor: float, rule_name: str = "threshold") -> DiagnosticVerdict:
    """Rule A: identical structure to Phase 12, floor swept as a parameter
    for the exploratory sensitivity sweep (Section 3)."""
    if not scored_documents:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "no_new_evidence", [], [])
    sc, sl = _base_supporting(scored_documents, floor)
    if sc and sl:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "conflicting_strong_evidence", sc, sl)
    if sc:
        return DiagnosticVerdict(rule_name, VERIFIED_CHALLENGER, None, sc, sl)
    if sl:
        return DiagnosticVerdict(rule_name, VERIFIED_LEADER, None, sc, sl)
    return DiagnosticVerdict(rule_name, UNRESOLVED, "weak_or_neutral", sc, sl)


def verify_requiring_min_supporting_docs(
    scored_documents: list[dict], floor: float = ENTAILMENT_FLOOR, min_docs: int = 2,
) -> DiagnosticVerdict:
    """Rule B/C (top-2 / multi-document agreement): requires at least
    `min_docs` independent documents to cross the floor for a side, not
    just one. NEW PARAMETER flagged: min_docs=2 is an illustrative choice
    (the smallest possible generalization from "1" to "more than 1"), not
    derived from any distribution statistic -- purely diagnostic."""
    rule_name = f"min_{min_docs}_supporting_docs"
    if not scored_documents:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "no_new_evidence", [], [])
    sc, sl = _base_supporting(scored_documents, floor)
    sc_ok = sc if len(sc) >= min_docs else []
    sl_ok = sl if len(sl) >= min_docs else []
    if sc_ok and sl_ok:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "conflicting_strong_evidence", sc_ok, sl_ok)
    if sc_ok:
        return DiagnosticVerdict(rule_name, VERIFIED_CHALLENGER, None, sc_ok, sl_ok)
    if sl_ok:
        return DiagnosticVerdict(rule_name, VERIFIED_LEADER, None, sc_ok, sl_ok)
    reason = "insufficient_corroboration" if (sc or sl) else "weak_or_neutral"
    return DiagnosticVerdict(rule_name, UNRESOLVED, reason, sc_ok, sl_ok)


def has_asymmetric_counter_evidence(
    scored_documents: list[dict], side: str, supporting_idx: list[int],
    contra_threshold: float = 0.5, asym_gap_threshold: float = 0.3,
) -> bool:
    """Detects the ramdocs_0294 pattern: a document (other than the ones
    already supporting `side`) that strongly contradicts `side`
    specifically while NOT similarly contradicting the other side --
    asymmetric, as opposed to a document that contradicts both roughly
    equally (usually just an irrelevant/noise document, not real
    disagreement -- see ramdocs_0476 in the report). NEW PARAMETERS
    flagged: contra_threshold=0.5 and asym_gap_threshold=0.3 are
    illustrative round numbers chosen for this diagnostic pass, not
    derived from the score distribution or from gold."""
    for d in scored_documents:
        if d["doc_index"] in supporting_idx:
            continue
        contra_side = d["contradiction_vs_challenger"] if side == "challenger" else d["contradiction_vs_leader"]
        contra_other = d["contradiction_vs_leader"] if side == "challenger" else d["contradiction_vs_challenger"]
        if contra_side > contra_threshold and (contra_side - contra_other) > asym_gap_threshold:
            return True
    return False


def verify_requiring_no_counter_evidence(
    scored_documents: list[dict], floor: float = ENTAILMENT_FLOOR,
) -> DiagnosticVerdict:
    """Rule D-like: the base Phase 12 rule, PLUS rejecting a verdict if
    another document shows asymmetric counter-evidence against the
    winning side (see has_asymmetric_counter_evidence)."""
    rule_name = "no_counter_evidence"
    if not scored_documents:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "no_new_evidence", [], [])
    sc, sl = _base_supporting(scored_documents, floor)
    if sc and has_asymmetric_counter_evidence(scored_documents, "challenger", sc):
        sc = []
    if sl and has_asymmetric_counter_evidence(scored_documents, "leader", sl):
        sl = []
    if sc and sl:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "conflicting_strong_evidence", sc, sl)
    if sc:
        return DiagnosticVerdict(rule_name, VERIFIED_CHALLENGER, None, sc, sl)
    if sl:
        return DiagnosticVerdict(rule_name, VERIFIED_LEADER, None, sc, sl)
    return DiagnosticVerdict(rule_name, UNRESOLVED, "weak_or_countered", sc, sl)


def verify_requiring_margin(
    scored_documents: list[dict], floor: float = ENTAILMENT_FLOOR, min_margin: float = 0.3,
) -> DiagnosticVerdict:
    """Rule D/E (entailment margin over the runner-up class): in addition
    to the floor, requires entailment - max(contradiction, neutral) >=
    min_margin -- rejects narrow argmax wins like the 0.42/0.30/0.28
    near-tie pattern found in Phase 12. NEW PARAMETER flagged:
    min_margin=0.3 is an illustrative round number, not distribution
    -derived."""
    rule_name = f"margin_{min_margin}"

    def margin_ok(entailment, contradiction):
        n = neutral(entailment, contradiction)
        return entailment >= floor and (entailment - max(contradiction, n)) >= min_margin

    if not scored_documents:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "no_new_evidence", [], [])
    sc = [d["doc_index"] for d in scored_documents if margin_ok(d["entailment_vs_challenger"], d["contradiction_vs_challenger"])]
    sl = [d["doc_index"] for d in scored_documents if margin_ok(d["entailment_vs_leader"], d["contradiction_vs_leader"])]
    if sc and sl:
        return DiagnosticVerdict(rule_name, UNRESOLVED, "conflicting_strong_evidence", sc, sl)
    if sc:
        return DiagnosticVerdict(rule_name, VERIFIED_CHALLENGER, None, sc, sl)
    if sl:
        return DiagnosticVerdict(rule_name, VERIFIED_LEADER, None, sc, sl)
    return DiagnosticVerdict(rule_name, UNRESOLVED, "weak_or_neutral", sc, sl)
