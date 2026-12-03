# Pre-registrations

Each round is committed **before** the runs it predicts. The commit order is checkable in this
repository; that is the only thing that makes any of this worth reading.

---

# Round 1 — the n=29 holdout (COMPLETE, reported)

## Why

Our then-headline predictor, `pull_iso` (r=-0.82 on n=16), was built *after* we knew which models
converge. A blind reviewer panel called this the paper's biggest problem, correctly. 13 models
already carried a `p_ft` measurement in the released log and had **no society run**, so their
predictor values were already fixed and public: running their societies was a genuine holdout.

## Predictions, fixed before the runs

1. Both `p_ft` and `pull_iso` correlate NEGATIVELY with final spread on the held-out 13.
2. `p_ft` reaches p<0.05 one-sided by permutation on the held-out 13.
3. On n=29 both remain negative with p<0.01.
4. `|r| >= 0.45` on n=29 for `p_ft`. Attenuation is expected (`expand_panel.py` records our own
   precedent: 15→28 took a related relation from -0.48 to -0.29 and killed it).

We did NOT predict significance for `pull_iso` on the 13, because its probe values were measured
after these predictions were written — it is held out on the outcome, not on the probe.

## Outcome

| prediction | result |
|---|---|
| 1. both negative | p_ft **-0.649** yes; pull_iso **-0.227** yes |
| 2. p_ft p<0.05 one-sided | **p=0.013** yes |
| 3. both negative, p<0.01 at n=29 | p_ft **-0.668**, pull_iso **-0.657**, both **p<0.001** yes |
| 4. p_ft \|r\|>=0.45 at n=29 | **0.668** yes |

**What we got wrong afterwards.** We read `pull_iso`'s weak holdout (-0.227) as evidence that its
in-sample -0.82 was inflated, and wrote that up as the paper falsifying itself. A blind area chair
showed that is not supportable: `pull_iso`'s standard deviation across the held-out 13 is **0.026**
against **0.075** in sample. Its variance collapsed, so the holdout cannot test it either way.
Williams on the holdout gives t(10)=-1.77, p=0.107 — the holdout does not distinguish `p_ft` from
`pull_iso`. That reading is withdrawn.

## What survives

`p_ft` predicts out of sample. `pull_md` (generic frame) does not predict anywhere: -0.056 in
sample, **+0.445** on the held-out 13, **+0.086** at n=29 — null to wrong-signed throughout.

---

# Round 2 — the n=47 prospective test (predictor fixed; societies NOT yet run)

## Why this round is stronger than round 1

Round 1's holdout was retrospective: the probe values happened to pre-exist. This one is
prospective by construction. `p_ft` for 18 new models is measured, committed, and public **before
any of their societies exist**. The commit containing these values precedes the commit containing
their outcomes.

It also fixes what round 1 could not. The panel has 29 models and 7 convergers, so the holdout
carried **2 events** and its r swings -0.649 → -0.360 (ns) when `claude-haiku-4.5` alone is
dropped. That is a population problem. 18 more models is the only fix.

## The 18 models

`probe_models.py` screened 35 candidates on one cheap call each; 17 were 404s or emitted no
parseable STANCE and were excluded **before** any analysis. The 18 survivors:
claude-sonnet-4.5, claude-3-haiku, gpt-4o, gpt-4o-mini, o3-mini, gpt-5, gemma-3-12b, gemma-3-4b,
llama-3.2-3b, llama-3.2-11b-vision, qwen3-30b-a3b, qwen3-14b, deepseek-r1-distill-llama-70b,
wizardlm-2-8x22b, nova-pro-v1, nova-lite-v1, sonar, hermes-3-llama-3.1-70b.

Their `p_ft` values are in `results/transfer_group_ft.log` as of this commit. Range -0.012..0.804,
sd 0.220 (the existing panel's sd is 0.135, so this set is at least as testable).

## The exclusion rule, fixed now, before the outcomes exist

**A model enters the analysis only if its `p_ft` fit has R² ≥ 0.5.** A slope from a fit explaining
less than half the variance is not a measurement.

This drops exactly two, and both are visible now: **gemma-3-4b (p_ft=0.650, R²=0.21)** and
**claude-3-haiku (p_ft=0.804, R²=0.48)**. They are the two *highest* p_ft values in the new set,
so if they converge they would single-handedly anchor the high-p_ft end — which is precisely why
the rule has to be fixed before their societies run rather than after.

The threshold is not tuned to this data: the existing 29-model panel spans R² **0.71–1.00**, so
0.5 lies entirely below it and excludes none of it.

**We will report the analysis both ways regardless.** If including the two low-R² models changes
the conclusion, that fact is the result and we say so.

## Predictions, fixed now

1. **Direction.** `p_ft` correlates NEGATIVELY with final spread on the 18 new models alone.
2. **Significance.** `p_ft` reaches p<0.05 one-sided by permutation on the 18 new models alone
   (R²≥0.5 subset, n=16).
3. **Pooled.** On the full panel (n≈45 after the R² rule), `p_ft` stays negative with p<0.001 and
   |r| ≥ 0.45.
4. **Convergers.** The new models yield at least 3 convergers, taking the panel past 10 and
   ending the 2-event problem. (If they do not, the panel is still too thin and we say so.)
5. **The frame contrast, at last testable out of sample.** `pull_iso` and `pull_md` will be
   measured on these 18 after the societies run. We predict `pull_iso` negative and `pull_md`
   null-or-positive, i.e. the contrast reproduces on models neither probe has seen. We do NOT
   predict significance for either on 18 models alone.

## Falsification

If `p_ft` on the 18 new models is not negative, or does not reach p<0.05 one-sided, then the
headline does not replicate prospectively and we withdraw it rather than pool it away. Round 1
would then read as a lucky 2-event holdout, which is what an area chair already suspects it may be.

---

# Round 2 — outcome. Four of five held. **Prediction 4 failed.**

| prediction | result |
|---|---|
| 1. `p_ft` negative on the 18 new | **-0.607** yes |
| 2. p<0.05 one-sided on the admitted new models | **p=0.0089** yes |
| 3. pooled negative, p<0.001, \|r\|>=0.45 | **-0.651**, p<0.0001, n=45 yes |
| 4. **>=3 new convergers, panel past 10** | **NO. One.** |
| 5. frame contrast reproduces on unseen models | pull_iso **-0.479**, pull_md **+0.178** yes |

## Prediction 4 failed, and we scored it wrong before noticing

Three of the 18 new models converged: hermes-3-llama-3.1-70b, **gemma-3-4b** (mean spread 2.0) and
**claude-3-haiku** (5.6). Two of those three are the models the R2>=0.5 admission rule excludes —
the very rule fixed in this file, before their societies existed, precisely so that we could not
choose later.

Under that rule the 18 new models contribute **one** converger, and the admitted panel holds **8
convergers in 45 models**, not the "past 10" this prediction required. Prediction 4 is not met.

Worse: `round2.py` applied the R2 gate to predictions 1-3 and scored prediction 4 **ungated**,
which reports "3 new convergers" and makes the prediction look met. We wrote "all five predictions
confirmed" on the strength of that. Nobody on our side caught it; a blind area chair did. A
pre-registration whose own scoring script silently switches rules between predictions is worth
nothing, and the switch happened to favour us.

Both are corrected here rather than quietly: prediction 4 **failed**, `round2.py` now gates every
prediction identically and prints both scorings side by side.

## What this costs, stated plainly

The flagship prospective result (n=16 admitted new models, r=-0.607) contains **one** converger.
It is therefore a graded fit across fifteen holds, not a replication of the 10-vs-37 separation
that the panel-level AUC describes. That is a materially weaker claim than we made, and it is the
claim the data support. The relation is still negative, still significant one-sided at the
registered threshold, and still measured on models whose probe values were published first — but
the prospective test does not demonstrate the converger/holder separation. It demonstrates that
p_ft orders the spread of models that mostly hold.

Predictions 1-3 and 5 stand as registered.

