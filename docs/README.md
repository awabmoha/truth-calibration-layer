# Documentation Guide

## Reading Order

1. **[../README.md](../README.md)**: what TCL is and how it ended (the program closed on November 28, 2026).
2. **[../TCL-Research-Program.md](../TCL-Research-Program.md)**: the master plan, with hypotheses H1-H6, the locked evaluation protocol, phase gates, pivots, and the change log.
3. **[../paper/TCL-Theory-Paper-v2.md](../paper/TCL-Theory-Paper-v2.md)**: the theory, including the joint objective, the trust vector, and why joint training could help.
4. **[phase1/TCL-Phase1-Kaggle-Checkpoint.md](phase1/TCL-Phase1-Kaggle-Checkpoint.md)**: the main Phase 1 results.
5. **[phase2/TCL-Phase2-Checkpoint.md](phase2/TCL-Phase2-Checkpoint.md)** and **[phase2/TCL-Phase2b-Checkpoint.md](phase2/TCL-Phase2b-Checkpoint.md)**: the Phase 2 results and the rerun.
6. **[../paper/acl-phase2/](../paper/acl-phase2/)**: the Phase 2 negative-result paper.
7. **[phase3/](phase3/)** and **[phase4/](phase4/)**: the Phase 3 tests (H4-T, self-consistency, grounding) and their re-run at 7B (Phase 4a).
8. **[final/TCL-Program-Synthesis.md](final/TCL-Program-Synthesis.md)**: every result in one place, then [final/TCL-Final-Analyses.md](final/TCL-Final-Analyses.md), the [literature review](final/reports/TCL%20novelty%20literature%20review.md), and the [paper outline](final/TCL-Paper-Outline.md).
9. **[../paper/tcl-final/](../paper/tcl-final/)**: the final paper, *Token Confidence Is Hard to Beat*, covering Phases 1-4a ([PDF](../paper/tcl-final/tcl-final.pdf)).

## Phase 1 (closed)

Documents in the order they were written. Each protocol was committed before the results it governs.

| Document | Role |
|---|---|
| [TCL-Phase1-Protocol.md](phase1/TCL-Phase1-Protocol.md) | Protocol for re-analyzing the TCL-v0 records (H1, H2) |
| [TCL-Phase1-Local-Checkpoint.md](phase1/TCL-Phase1-Local-Checkpoint.md) | Results: H1 and H2 fail on TCL-v0 records; defects found |
| [TCL-Phase1-Kaggle-Protocol.md](phase1/TCL-Phase1-Kaggle-Protocol.md) | Protocol for the corrected replication (H1-R, H2-R), with amendments |
| [TCL-Phase1-Kaggle-Checkpoint.md](phase1/TCL-Phase1-Kaggle-Checkpoint.md) | Results: H1-R passes at the threshold, H2-R fails; baselines; layer sweep |
| [TCL-Phase1-Label-Audit.md](phase1/TCL-Phase1-Label-Audit.md) | Label error rates on 600 audited test answers |

## Phase 2 (closed: H3 fails)

| Document | Role |
|---|---|
| [TCL-Labeling-Rule-v3.md](phase2/TCL-Labeling-Rule-v3.md) | Correctness labeling rule for Phase 2, with validation on the Phase 1 audit |
| [TCL-Phase2-Protocol.md](phase2/TCL-Phase2-Protocol.md) | Locked protocol for H3-T (transfer) and H3-J (joint objective): data, arms, training, evaluation, decision rules |
| [TCL-Phase2-Checkpoint.md](phase2/TCL-Phase2-Checkpoint.md) | Results: H3-T and H3-J fail; joint training helps in-distribution but does not transfer; label audit; setup problems found |
| [TCL-Phase2b-Protocol.md](phase2/TCL-Phase2b-Protocol.md) | Locked protocol for the one rerun of arms C and D with the end-of-turn token in the LM target |
| [TCL-Phase2b-Checkpoint.md](phase2/TCL-Phase2b-Checkpoint.md) | Results: the fix works, H3-T and H3-J fail again; the joint-transfer claim is dropped |

## Phase 3 (done: H4-T and H4 fail)

| Document | Role |
|---|---|
| [TCL-Phase3-Protocol.md](phase3/TCL-Phase3-Protocol.md) | Locked protocol for H4-T: can a head trained on a mixture of datasets, given raw confidence, beat raw confidence on a held-out dataset (including the new PopQA)? |
| [TCL-Phase3-Checkpoint.md](phase3/TCL-Phase3-Checkpoint.md) | Results: H4-T fails (1 of 6 pairs); mixture training helps but not enough; TCL's correctness dimension becomes calibrated raw confidence |
| [TCL-Phase3-H4-Consistency-Protocol.md](phase3/TCL-Phase3-H4-Consistency-Protocol.md) | Locked protocol for H4 (self-consistency): can a one-pass head predict how consistently the model answers, and does that add to raw confidence on a held-out dataset? |
| [TCL-Phase3-H4-Consistency-Checkpoint.md](phase3/TCL-Phase3-H4-Consistency-Checkpoint.md) | Results: self-consistency is learnable from one pass on every pair, but adds to raw confidence on 3 of 6 (4 needed); H4 fails by one pair |
| [TCL-Phase3-H4-Grounding-Protocol.md](phase3/TCL-Phase3-H4-Grounding-Protocol.md) | Locked protocol for H4 (grounding): can a one-pass head tell whether an answer is supported by the given passage, and does that add to raw confidence on held-out reading-comprehension data? |
| [TCL-Phase3-H4-Grounding-Checkpoint.md](phase3/TCL-Phase3-H4-Grounding-Checkpoint.md) | Results: grounding is learnable but adds to raw confidence on 2 of 7 pairs, mostly by spotting irrelevant passages; NLI label wrong on 23 of 100; H4 fails for every dimension |

## Phase 4 (4a done: H4-T and H4 fail at 7B)

| Document | Role |
|---|---|
| [TCL-Phase4a-Protocol.md](phase4/TCL-Phase4a-Protocol.md) | Locked protocol for Phase 4a: Phase 3's three tests (H4-T, self-consistency, grounding) re-run unchanged on Qwen2.5-7B, with one grounding-label fix chosen before any 7B data |
| [TCL-Phase4a-Checkpoint.md](phase4/TCL-Phase4a-Checkpoint.md) | Results: H4-T fails (0 of 3); self-consistency passes 2 of 3 but not PopQA; grounding not testable (the 7B model refuses irrelevant passages); scale comparison and the Phase 3 grounding rerun with the fixed label |

## Final (program closed November 28, 2026)

| Document | Role |
|---|---|
| [TCL-Program-Synthesis.md](final/TCL-Program-Synthesis.md) | Every preregistered test in one place and the five findings that hold across phases |
| [TCL-Final-Analyses.md](final/TCL-Final-Analyses.md) | Exploratory reporting analyses: minimum detectable effects, the weak-confidence pattern corrected for its artifacts, and how the choice of token-probability baseline changes the verdict |
| [TCL novelty literature review](final/reports/TCL%20novelty%20literature%20review.md) | Which findings are already known and which are new, with closest prior work, reviewer risks, and verified references; research notes in [final/research_notes/](final/research_notes/) |
| [TCL-Paper-Outline.md](final/TCL-Paper-Outline.md) | Positioning, contributions, section plan, and the checks to do before submission |

## Archive

[archive/tcl-v0/](archive/tcl-v0/) holds the June 2026 TCL-v0 work: experiment plans, evidence reports, runbooks, and Kaggle run logs. Each file carries an "Archived" note. Their conclusions are superseded by Phase 1, which re-tested them on larger, corrected data.
