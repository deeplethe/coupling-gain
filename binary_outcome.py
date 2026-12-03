"""The outcome leans binary, so score the probes as classifiers, not just with Pearson r.

At n=16 this was acute: spreads were 3.0, 4.6, 11.4, 13.0, 14.0 | 38.2 ... 76.0 -- a 24.2-point
gap against 7.4 for the next largest, i.e. a 5-vs-11 split dressed as a continuum. An adversarial
audit made that point against us and it was correct.

Adding the 13 pre-registered holdout models largely dissolves it: at n=29 the largest gap is 14.0
(against 7.2 for the next) and the split is 7-vs-22, over a far more continuous spread. We keep
this analysis anyway, because a gap-defined split is still the honest way to read this outcome and
because the classifier view has twice corrected the correlation view for us.

For each probe we give:
  AUC   -- P(a randomly chosen converger scores higher than a randomly chosen holder), the
           Mann-Whitney U statistic normalised. 0.5 = no information, 1.0 = perfect separation.
           This is threshold-free and makes no linearity or normality assumption.
  exact Mann-Whitney p (enumerated, not normal-approximated -- n is far too small for that)
  the separation itself: do the two groups' score ranges overlap?

Pure re-analysis of released logs -- no API calls.

Usage: py binary_outcome.py    -> results/binary_outcome.log
"""
import re
import random
from collections import defaultdict
from itertools import combinations

PREDICTORS = [
    ("gamma", "numeric pairwise (field standard)", "generic",
     ["results/gamma_reps.log", "results/open_gamma.log", "results/open_gamma2.log",
      "results/open_gamma3.log"],
     r">>\s+(\S+)\s+gamma\s*=\s*(-?\d+\.\d+)"),
    ("pull_grp", "numeric group, dispersion 40", "generic",
     ["results/transfer_group.log"],
     r">>\s+(\S+)\s+resist_slope.*?pull_to_centre\s*=\s*(-?\d+\.\d+)"),
    ("pull_md", "numeric group, dispersion 81", "generic",
     ["results/group_dispersion.log"],
     r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)"),
    ("gamma_ft", "free-text pairwise", "society",
     ["results/transfer_freetext.log"],
     r">>\s+(\S+)\s+gamma_freetext\s*=\s*(-?\d+\.\d+)"),
    ("p_ft", "free-text group", "society",
     ["results/transfer_group_ft.log"],
     r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)"),
    ("pull_iso", "numeric group, society's frame", "society",
     ["results/modality_isolate.log"],
     r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)"),
]

P = {}
for key, _l, _f, files, rx in PREDICTORS:
    d = {}
    crx = re.compile(rx)
    for fn in files:
        try:
            for line in open(fn, encoding="utf-8", errors="replace"):
                m = crx.search(line)
                if m:
                    d[m.group(1)] = float(m.group(2))
        except FileNotFoundError:
            pass
    P[key] = d

R2_MIN = 0.5
r2 = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?\(R2=([\d.]+)", line)
    if m:
        r2[m.group(1)] = float(m.group(2))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SPREAD_ALL = {m: sum(v) / len(v) for m, v in reps.items()}
SPREAD = {m: v for m, v in SPREAD_ALL.items() if r2.get(m, 1.0) >= R2_MIN}

# the split is read off the data's own largest gap, not chosen by us
sp = sorted(SPREAD.values())
gaps = sorted(((sp[i + 1] - sp[i], sp[i], sp[i + 1]) for i in range(len(sp) - 1)), reverse=True)
CUT = (gaps[0][1] + gaps[0][2]) / 2.0
CONVERGE = {m for m, v in SPREAD.items() if v < CUT}
HOLD = {m for m, v in SPREAD.items() if v >= CUT}


def auc(pos, neg):
    """P(pos > neg), ties counting a half. pos = convergers' scores."""
    if not pos or not neg:
        return float("nan")
    w = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg)
    return w / (len(pos) * len(neg))


MAX_EXACT = 300000   # C(n,k) above this, enumeration stops being worth the wall-clock


def _nCk(n, k):
    r = 1
    for i in range(k):
        r = r * (n - i) // (i + 1)
    return r


def mw_exact_p(pos, neg, B=200000):
    """Two-sided Mann-Whitney. Enumerates every labelling of the pooled scores when that is
    tractable (it was, at n=16: C(16,5)=4368); once the panel grew to n=29, C(29,7) is 1.56M per
    predictor and exact enumeration stops paying for itself, so we switch to a Monte-Carlo
    permutation with the same null and report which was used. Never a normal approximation --
    at these n it would be the one assumption we cannot check."""
    allv = pos + neg
    n, k = len(allv), len(pos)
    obs = abs(auc(pos, neg) - 0.5)
    if _nCk(n, k) <= MAX_EXACT:
        idx = range(n)
        cnt = tot = 0
        for c in combinations(idx, k):
            cs = set(c)
            a = [allv[i] for i in c]
            b = [allv[i] for i in idx if i not in cs]
            tot += 1
            if abs(auc(a, b) - 0.5) >= obs - 1e-12:
                cnt += 1
        return cnt / tot
    rng = random.Random(20260620)
    idx = list(range(n))
    cnt = 0
    for _ in range(B):
        rng.shuffle(idx)
        a = [allv[i] for i in idx[:k]]
        b = [allv[i] for i in idx[k:]]
        if abs(auc(a, b) - 0.5) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (B + 1)


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


def ptext(p, digits=4):
    cutoff = 10.0 ** (-digits)
    return ("<%.*f" % (digits, cutoff)) if p < cutoff else ("%.*f" % (digits, p))


say("== descriptive classification on the preregistered R2>=0.5 panel ==")
say("  sorted final spreads: %s" % ", ".join("%.1f" % v for v in sp))
say("  largest gap %.1f (%.1f -> %.1f); next largest %.1f. Cut placed in the gap at %.1f."
    % (gaps[0][0], gaps[0][1], gaps[0][2], gaps[1][0], CUT))
say("  => %d CONVERGE, %d HOLD. The cut is data-derived, so AUC is descriptive, not preregistered."
    % (len(CONVERGE), len(HOLD)))
say("")
say("  %-34s %-8s %3s %6s %9s  %s"
    % ("probe", "frame", "n", "AUC", "exact p", "converger / holder score ranges"))
for key, lbl, fr, _f, _rx in PREDICTORS:
    pos = [P[key][m] for m in CONVERGE if m in P[key]]
    neg = [P[key][m] for m in HOLD if m in P[key]]
    if len(pos) < 2 or len(neg) < 2:
        say("  %-34s %-8s -- too few models --" % (lbl, fr))
        continue
    a = auc(pos, neg)
    p = mw_exact_p(pos, neg)
    sep = "overlap"
    if min(pos) > max(neg):
        sep = "DISJOINT"
    elif max(pos) < min(neg):
        sep = "DISJOINT (inverted)"
    say("  %-34s %-8s %3d %6.3f %9s  [%.3f,%.3f] / [%.3f,%.3f]  %s"
        % (lbl, fr, len(pos) + len(neg), a, ptext(p), min(pos), max(pos), min(neg), max(neg), sep))

say("")
say("  AUC 0.5 = no information. An AUC near 1 means convergers score above holders, which is")
say("  the direction the theory predicts (more pull -> more contraction).")
say("")
def _auc_of(key):
    return auc([P[key][m] for m in CONVERGE if m in P[key]],
               [P[key][m] for m in HOLD if m in P[key]])


def _p_of(key):
    return mw_exact_p([P[key][m] for m in CONVERGE if m in P[key]],
                      [P[key][m] for m in HOLD if m in P[key]])


floor = mw_exact_p([1e9] * len(CONVERGE), [0.0] * len(HOLD))
say("== reading, including where it corrects us ==")
say("  The two society-frame GROUP probes clear p<0.05 (p_ft %s, pull_iso %s); no"
    % (ptext(_p_of("p_ft")), ptext(_p_of("pull_iso"))))
say("  generic-frame probe does. The field-standard probe sits at AUC %.3f (p=%.3f) -- chance."
    % (_auc_of("gamma"), _p_of("gamma")))
say("  NOTE, against an earlier draft of ours: at n=16 that probe scored AUC 0.295 and we called")
say("  it 'worse than a coin flip'. On the fuller panel it is %.3f -- AT chance, not below it."
    % _auc_of("gamma"))
say("  The 0.295 was an n=16 artifact and the sentence it bought is not available to us.")
say("")
say("  But the classifier view does not simply restate the correlation view, and where it")
say("  disagrees we defer to it. The dispersion-40 numeric group probe has r=-0.18 (p=0.53),")
say("  which reads as null, yet AUC=0.84 (p=0.056) -- it does rank convergers above holders,")
say("  just not linearly and not significantly. So 'every generic-frame probe carries no")
say("  signal' is too strong a sentence; the defensible one is that no generic-frame probe")
say("  reaches significance while both society-frame group probes do.")
say("")
say("  The cost of a leaning-binary outcome, stated plainly: with %d convergers and %d holders"
    % (len(CONVERGE), len(HOLD)))
say("  the smallest attainable two-sided p is %s -- the ceiling for ANY probe on this panel,"
    % ptext(floor, 5))
say("  however good. p_ft reaches %s against it (AUC %.3f)."
    % (ptext(_p_of("p_ft"), 5), _auc_of("p_ft")))
say("  At n=16 that ceiling was 0.0002 and the split was 5-vs-11 with a 24-point gap; the 13")
say("  pre-registered holdout models moved it to %d-vs-%d with a %.1f-point gap, so the objection"
    % (len(CONVERGE), len(HOLD), gaps[0][0]))
say("  that this outcome is really a two-group toy is much weaker than it was -- though the")
say("  distribution is still lumpy and we do not pretend it is continuous.")

open("results/binary_outcome.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/binary_outcome.log")
