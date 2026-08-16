# ConsensAI — Results Summary (Phases 1–18)

Paper-ready results narrative, generated in Phase 19 from frozen Phase 1–18
artifacts only. No new model or NLI calls; no historical file modified.
Interactive figures: see the Phase 19 dashboard artifact.

## 1. Setup

Three local agents (Llama3.2-3B, Qwen2.5-7B, Gemma3-4B) independently answer
RAMDocs (Wang et al., COLM 2025) questions over a pooled, conflict-prone
document set. Claims are clustered by NLI+lexical equivalence, then combined
by one of several mechanisms. All results below are on the frozen 250-example
test split (seed=42) unless otherwise noted.

## 2. Individual agents and baselines

| System | Accuracy |
|---|---|
| Gemma3-4B | 68.0% |
| Llama3.2-3B | 71.2% |
| B3 — evidence-quality weighting | 73.2% |
| B1 — equal-weight majority vote | 74.4% |
| B2 — confidence-weighted vote | 75.2% |
| Phase 13 — integrated retrieval + verification loop | 77.6% |
| Qwen2.5-7B (best individual agent) | 83.2% |
| **B4 — persistent trust (primary system)** | **79.2%** |
| B5 — challenge (decision-identical to B4) | 79.2% |

B3 (evidence quality) underperforms even the naive B1 baseline. B4 persistent
trust is the strongest multi-agent mechanism, +4.8 points over B1, though it
does not reach the strongest individual agent (Qwen) alone.

## 3. Why B4 beats B1

Gain/loss decomposition (n=250): 13 rescues (B1 wrong → B4 correct), 1
regression (B1 correct → B4 wrong), net +12 examples = +4.8 accuracy points.
The effect is **concentrated, not broad**: only 14/250 examples (5.6%) change
correctness at all. Final trust tracks empirical accuracy within ~0.3 points
for every agent (Llama 0.710 vs 0.712 actual; Qwen 0.829 vs 0.832; Gemma
0.679 vs 0.680), and the trust ordering exactly matches the accuracy
ordering. On the 21 minority-truth cases (where B1 structurally cannot win,
since no majority cluster exists), B4 gets 12/21 (57.1%) correct — B1 gets
0/21 by construction. Errors concentrate at low/medium decision margin
(46.3% accuracy) vs. large margin (85.1%), though the small-vs-medium
ordering is not itself monotonic.

B4's gain is not primarily "protecting Qwen": Qwen-correct-but-overridden
happens 15 times (6.0%) vs. Qwen-wrong-rescued only 5 times (2.0%) — a net
−10 relative to Qwen specifically, offset by gains elsewhere in the
mechanism.

## 4. What didn't work (negative and null results)

- **B3 (evidence quality)**: worse than B1, the naive baseline it was meant
  to beat.
- **B5 (challenge)**: produces decision-for-decision identical output to B4
  (0/250 examples differ) — the challenge-bonus mechanism structurally never
  changes a decision.
- **Targeted retrieval + verification (Phases 11–12)**: `VERIFIED_CHALLENGER`
  precision is 28.6% (n=7, 5 false positives) — *below* the 44.1% baseline
  challenger-correct rate. Acting on this signal is worse than ignoring it.
- **Integrated retrieval+verification loop (Phase 13)**: 77.6%, a −1.6 point
  regression from B4. Of 7 decisions it changes relative to B4: **0 rescues,
  4 regressions, 3 wrong→wrong** — every single change is neutral or
  harmful. An ablation control (verification disabled) reproduces B4's 79.2%
  exactly, ruling out an architecture artifact as the cause.
- **Verification calibration study (Phase 14)**: no legitimate independent
  calibration set existed (only 8/100 calibration examples had ever been
  used); every threshold/rule sweep was exploratory on the same 127 events;
  no gold-blind fix was found for the challenger-side precision problem.
- **Adaptive/decayed trust (Phase 15)**: fixes B4's synthetic lock-in
  demonstration (trust reaches 0.18–0.32 instead of B4's frozen 0.51 after a
  90%→10% regime change) but never exceeds B4 on real data, and the decayed
  variant introduces a new failure mode — near-constant oscillation across
  the 0.5 "trust it" threshold under genuinely stationary 50% performance
  (up to 199/199 crossings).

## 5. Generalization: three independent holdouts

| Holdout | n | B1 | B4 | Δ | Rescues | Regressions | McNemar p |
|---|---|---|---|---|---|---|---|
| Development/test | 250 | 74.4% | 79.2% | **+4.8** | 13 | 1 | — |
| Phase 16 (`unused_ids`) | 150 | 73.3% | 77.3% | **+4.0** | 6 | 0 | 0.031 |
| Phase 18 (`calibration_ids` remainder) | 92 | 76.1% | 76.1% | **0.0** | 2 | 2 | 1.0 |

Two positive replications and one null result, all reported together. The
Phase 18 null is the smallest sample (n=92) and rests on only 4 discordant
pairs — consistent with limited statistical power rather than evidence
against the mechanism. Phase 18 also exhausted the entire 500-example
RAMDocs dataset: no further genuinely-blind holdout is possible without
reuse or a new dataset.

## 6. Known limitation (not resolved, not hidden)

B4's Beta(1,1), no-decay trust update exhibits **lock-in under non-stationary
reliability**: in a synthetic 90%-correct → 10%-correct regime change, trust
stays at 0.5099 and never crosses below the "trust it" threshold even after
100 consecutive wrong observations. This is mathematically inherent to the
no-decay design (marginal trust shift shrinks as 1/(n+2)). The real RAMDocs
benchmark does not appear to exercise this failure mode (trailing-window vs.
cumulative-trust gap stays under 0.10 throughout the real sequence), so B4's
strong measured performance here should not be read as evidence the lock-in
risk is solved — only that this particular benchmark doesn't trigger it.

## 7. Final supported architecture

```
Question → Independent Agents → Claims → Claim Clustering
  → Persistent Trust Store (Beta(1,1), cold start 0.5, no decay)
  → Trust-Weighted Aggregation → Final Decision → Post-Hoc Evaluation
```

Challenge, targeted retrieval, and verification exist in the codebase
(`consensai/baselines/challenge.py`, `consensai/retrieval.py`,
`consensai/verification.py`) but are excluded from the primary decision
path by measured evidence (Sections 3–4 above), not by omission. This
exclusion is structurally enforced in `consensai/system.py`, which imports
none of them.

## 8. Headline claims safe to make in a paper

- "B4 persistent trust beats equal-weight voting by 4.8 points on a
  250-example RAMDocs test set, replicating at +4.0 points on an
  independent 150-example holdout (exact McNemar p=0.031) and landing at a
  null result on a second, smaller (n=92) independent holdout."
- "A fully-implemented retrieval+verification extension measurably
  underperforms the simpler trust mechanism, tracing to a
  precision-insufficient verification signal (28.6%, below the 44.1%
  do-nothing baseline)."
- "The trust estimator has a real, quantified non-stationary lock-in
  limitation, reproduced synthetically, that the benchmark itself does not
  happen to exercise."

Overstated claims to avoid: treating any single holdout's McNemar p-value as
strong proof; claiming adaptive trust "solves" lock-in (it doesn't help on
real data and adds a new instability); claiming the multi-round
challenge/verification loop improves consensus (measured false).
