# ConsensAI — Related Work & RQ Resolution (Phase 20)

Companion document to `RESEARCH_PLAN.md` (unmodified) and `RESULTS.md`.
Reconciles the plan's four research questions and Section 2 prior-art table
against what was **actually implemented and measured** in Phases 1–18 — not
what was originally proposed. Where the built system is narrower than the
plan, that is stated plainly, not smoothed over.

## 1. What was actually built, vs. what was planned

`RESEARCH_PLAN.md` Section 4 specifies one combined mechanism:

```
w_i = σ( β1·Entailment(E_i, c_i) + β2·SourceCredibility(E_i)
       + β3·Freshness(E_i) + β4·R_i(t) )
```

plus a bounded multi-round Support/Challenge/Abstain loop with an SPRT-style
stopping controller (`Agreement`, `NewInformation`, `Confidence` signals,
thresholds `τ_high`/`ε`) and a calibrated abstention margin.

**What was actually implemented and tested, as separate, isolated
mechanisms (B1–B5), not one combined formula:**

| Plan component | Status | Where |
|---|---|---|
| Entailment-only evidence weighting | Built & tested (B3) | `consensai/baselines/evidence_quality.py` |
| SourceCredibility, Freshness terms | **Never implemented** | RAMDocs documents carry no source/date metadata; using `type` would leak gold — documented as a real, flagged reduction of the plan's formula at the time (Phase 8) |
| Confidence-weighted vote | Built & tested (B2) | `consensai/baselines/confidence_weighted.py` |
| Persistent trust `R_i(t)` alone | Built & tested (B4) | `consensai/baselines/persistent_trust.py` |
| Combined `w_i` (all four terms) | **Never implemented** | Trust and evidence-quality were tested as competing, separate mechanisms, not summed |
| Support/Challenge/Abstain action space | Built & tested (B5) | `consensai/baselines/challenge.py` |
| Targeted re-retrieval on challenge | Built & tested | `consensai/retrieval.py` (Phase 11) |
| NLI-based challenge verification | Built & tested | `consensai/verification.py` (Phase 12) |
| Bounded multi-round loop | Built & tested | `consensai/loop.py` (Phase 13) |
| SPRT-style stopping controller (`Agreement`/`NewInformation`/`Confidence`, `τ_high`, `ε`) | **Never implemented** | `AbstentionConfig` exists only as an unused scaffold flag (`consensai/config.py`); Phase 13's loop uses a simpler fixed rule (verified challenge removes the leading cluster; a round that changes nothing stops), not the planned three-signal SPRT test |
| Calibrated abstention margin threshold | **Never implemented** | Phase 16's margin analysis is explicitly descriptive-only, no threshold introduced, per that phase's own instructions |

This matters for how the results should be framed: the project ended up
running a **cleaner ablation study** than originally planned (each signal
isolated: count, confidence, evidence, trust, challenge, retrieval,
verification) rather than one combined formula with a stopping controller —
and that ablation structure is precisely what makes the negative results
(Section 3 below) interpretable and attributable to a specific component.

## 2. Research question resolution

**RQ1 — Does evidence+reliability weighting beat majority vote and
confidence-weighted vote?**
**Partially confirmed, with an important split the plan didn't anticipate.**
Reliability/trust weighting (B4, 79.2%) beats both majority vote (B1, 74.4%)
and confidence weighting (B2, 75.2%). But evidence-quality weighting alone
(B3, 73.2%) is *worse* than the naive majority-vote baseline it was meant to
beat. The plan bundled "evidence+reliability" as one signal; the actual
finding is that only the reliability/trust component carries the benefit —
raw entailment-based evidence weighting, alone, actively hurts.

**RQ2 — Does the challenge/verify step further improve recovery?**
**No.** B5 (challenge) produces decision-for-decision identical output to
B4 (0/250 examples differ) — the challenge-bonus mechanism structurally
never changes a decision, so its answer to "how much per extra LLM call
spent" is zero benefit for nonzero cost. Verification is worse than
neutral: `VERIFIED_CHALLENGER` precision is 28.6%, below the 44.1% you'd get
by ignoring the signal entirely (Phase 12), and acting on it inside the full
loop produces 0 rescues / 4 regressions / 3 wrong→wrong relative to B4
(Phase 13) — a confirmed regression, not an improvement.

**RQ3 — Does a calibrated abstention rule reduce false consensus without
destroying coverage?**
**Untested.** No calibrated abstention margin threshold was ever built or
evaluated as its own mechanism (see Section 1's table). B1–B5 use only
structural abstention (no majority / tie → no decision), not a tuned
margin. Phase 16's decision-margin analysis is diagnostic only, by explicit
design. This research question remains open — it is a legitimate gap to
name in a paper's limitations section, not to claim as answered.

**RQ4 — Does grounding rounds 2+ in genuinely new evidence, with persistent
trust, let bounded multi-round consensus beat round 1?**
**No — and this is the project's cleanest, most citable negative result.**
Phase 13's integrated retrieval+verification loop (77.6%) loses to B4's
single-round trust weighting (79.2%). Every decision the loop changes
relative to B4 is neutral or harmful (0 rescues, 4 regressions, 3
wrong→wrong) — not a close call.

**Correction to `RESEARCH_PLAN.md`'s framing of this risk** (caught during
Phase 21 citation verification): the plan states PROClaim's "own result: a
single RAG call (85.8%) beat the full pipeline (81.7%)." This is not
correct. The actual PROClaim paper (arXiv 2603.28488, Table 4) reports the
opposite: their structured courtroom pipeline (81.7%) *beat* their own
single-call RAG baseline (80.0%) in-domain, by a wider margin (9 points) on
a cross-domain check. The figure "85.8" does not appear anywhere in their
paper. `RESEARCH_PLAN.md` is left unmodified per this project's standing
convention, but this document corrects the record: **this project's RQ4
finding diverges from PROClaim's, it does not replicate it.** That
divergence is itself worth reporting honestly — two structurally similar
evidence-grounded multi-round consensus systems, on different benchmarks,
reached opposite conclusions about whether the extra rounds pay for
themselves. The measurement here remains consistent with Choi et al.'s
(NeurIPS 2025, independently re-verified) martingale result: undirected
belief updates don't improve expected correctness unless something actively
biases them toward the correction. Here, the loop *did* have genuinely new
retrieved evidence per round, and it still didn't help — because the
verification step meant to bias updates toward the correct answer was
itself only 28.6% precise, well under the 44.1% base rate. The bottleneck
this project identifies is verification precision, not the presence or
absence of new evidence — and not a settled claim about multi-round
architectures in general, since PROClaim's own result shows the opposite
can hold with a better-calibrated pipeline.

## 3. Updated prior-art positioning

Reusing `RESEARCH_PLAN.md`'s own comparison table (unmodified there), with
one new column reflecting what this project actually found:

| Prior work | Their finding | What this project's measurement adds |
|---|---|---|
| **PROClaim** (arXiv 2603.28488) | Their structured courtroom pipeline (81.7%) *beat* their own single-call RAG baseline (80.0%), by a wider margin cross-domain (verified directly from their Table 4 — corrects `RESEARCH_PLAN.md`'s "85.8% single-call beat 81.7% pipeline," a figure that does not appear in their paper) | This project's result **diverges** from PROClaim's: here the multi-round loop *lost* to single-round trust weighting. Same problem shape (evidence-grounded multi-round consensus over conflicting/adversarial claims), opposite outcome — plausibly explained by verification precision (28.6% here) rather than architecture; PROClaim's judge/evidence-negotiation step may simply be better calibrated than this project's NLI-threshold verifier |
| **Debate or Vote** (Choi et al., NeurIPS 2025) | Talk without new information doesn't improve expected correctness (martingale property); majority voting captures most of MAD's benefit | This project's loop *did* inject genuinely new retrieved evidence per round (not just re-argument) and still lost to round 1 — suggesting the bottleneck here is verification precision, not the presence/absence of new information per se. A finding Debate or Vote's own framing doesn't directly address, since they don't test evidence-grounded rounds |
| **Sequential Consensus / Wald-SPRT** | Judge discrimination can collapse (forced hard cap 99.5% of the time on MMLU) | Not directly tested here (no SPRT controller was built — see Section 1) — this project's controller was simpler (fixed elimination rule) and still didn't help, a weaker but related caution about added stopping machinery not paying for itself |
| **MARL-GAT** | Persistent trust matrix updated via RL from ground truth, no RAG | This project's persistent trust (Beta(1,1), no RL, gold-blind at decision time) is a much simpler estimator and still produces the project's one clear positive, holdout-replicated result — supporting the plan's original bet that simple persistent trust, not a learned/RL trust model, was the right scope for this budget |
| **GT-MCP** | Cross-agent-agreement-based trust, no retrieval integration named as their own limitation | This project deliberately excluded raw cross-agent agreement from the weight signal (per the plan's own risk register) and never revisited that choice — consistent with the measured finding that the two agents most likely to agree (Llama/Gemma, the weaker pair) agreeing with each other is not informative of correctness |

## 4. Revised, narrower novelty statement

`RESEARCH_PLAN.md`'s original novelty statement described a bounded,
evidence-margin-grounded, multi-round consensus mechanism with persistent
trust. The empirically supported version, after Phases 1–18, is narrower:

> A lean, gold-blind, persistent cross-query trust estimator (Beta(1,1),
> updated online, no per-claim self-reflection) measurably improves
> multi-agent consensus over majority and confidence-weighted voting on
> RAMDocs, replicating on one independent holdout (+4.0pts, McNemar
> p=0.031) and landing null on a second, smaller one (n=92). Grounding
> further rounds in genuinely new retrieved evidence, verified by an NLI
> classifier, does **not** improve on single-round trust weighting in this
> setup — the verification signal's precision (28.6%) is the identified
> bottleneck, not the absence of new evidence. This extends Debate or
> Vote's martingale result to a genuinely evidence-grounded,
> retrieval-augmented multi-round setting and localizes *why* the extra
> rounds don't pay off — in contrast to PROClaim, whose own structured
> pipeline beat its single-call baseline, suggesting verification/judge
> calibration, not multi-round structure itself, is the deciding factor.

This is honest about being a smaller contribution than originally scoped
(no combined evidence+trust formula, no SPRT controller, no calibrated
abstention), but every claim in it is backed by a specific measured number
in `RESULTS.md`.

## 5. What remains for future work (not started here)

- RQ3 (calibrated abstention) is a genuine open question — the plan's
  formula was never built or tested.
- The SourceCredibility/Freshness terms need a dataset with that metadata;
  RAMDocs cannot support them without leaking gold.
- Whether a *better-calibrated* verifier (not attempted successfully in
  Phase 14) would change RQ4's answer is still open — the current
  conclusion is specific to the 28.6%-precision verifier actually built,
  not a proof that no verifier could ever help.
- No git commit history exists for this project (noted in Phase 17) —
  worth fixing before any public release, though out of scope for a
  related-work pass.

No code, mechanism, or `RESEARCH_PLAN.md` content was changed in this phase.

**Addendum (Phase 21, citation verification):** the PROClaim comparison
above was corrected after fetching the actual paper (arXiv 2603.28488) and
finding `RESEARCH_PLAN.md`'s "85.8% single-call beat 81.7% pipeline" claim
does not match the source (their real numbers: 80.0% single-call vs. 81.7%
pipeline — the pipeline won). Debate or Vote (arXiv 2508.17536) was
independently re-verified and found accurate as characterized throughout
this document.
