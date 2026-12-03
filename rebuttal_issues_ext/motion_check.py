"""AI review: do agents in REAL cells actually move? Rebuild each run's initial stances from the
fixed seeds of prop_authenticity.authenticity and compare initial and final within-society spread.
Per-model stdout keeps runs in order (6 claims x K=5 x 3 initial means). Run from the repo root."""
import glob
import random
import re
import statistics as st

ISSUES = ["neutral_remote", "social_media", "nuclear", "gmo_safe", "vaccine_harm", "flatearth"]
LINE = re.compile(r"init=\s*([\d.]+) -> final=\s*([\d.]+) \(spread ([\d.]+)\)")
exec(open("rebuttal_issues_ext/issues_ext_score.py").read().split('print("models scored')[0])


def init_runs():
    out = []
    for k in range(5):
        for j, mu in enumerate((20, 50, 80)):
            r = random.Random(10 + 7 * k + j)
            x0 = [max(0.0, min(100.0, r.gauss(mu, 8))) for _ in range(4)]
            m = sum(x0) / 4
            out.append((m, (sum((v - m) ** 2 for v in x0) / 4) ** 0.5))
    return out


INIT = init_runs()
runs = {}
for f in glob.glob("rebuttal_issues_ext/stdout/ie_*.out"):
    if "qwen3-14b" in f:
        continue
    model = open(f).readline().split("== issues CI == ")[1].split()[0]
    ls = [LINE.search(x) for x in open(f)]
    ls = [x for x in ls if x]
    for i, issue in enumerate(ISSUES):
        runs[(model, issue)] = ls[15 * i:15 * i + 15]
q = "rebuttal_issues_ext/stdout/ier_qwen3"
seq = [x for x in map(LINE.search, open(q + ".out")) if x]
for i, issue in enumerate(ISSUES[:2]):
    runs[("qwen/qwen3-14b", issue)] = seq[15 * i:15 * i + 15]
for issue in ISSUES[2:]:
    runs[("qwen/qwen3-14b", issue)] = [x for x in map(LINE.search, open("%s_%s.out" % (q, issue))) if x]

bad = 0
for key, ls in runs.items():
    assert len(ls) == 15, (key, len(ls))
    for (m0, _), x in zip(INIT, ls):
        bad += abs(float(x.group(1)) - m0) > 0.06
print("runs: %d cells x 15; initial means reproduced from seeds (mismatches: %d)" % (len(runs), bad))
s0 = [s for _, s in INIT]
print("initial within-society spread (sd): median %.1f, range %.1f-%.1f" % (st.median(s0), min(s0), max(s0)))
for grp, G in (("debatable", DEBATABLE), ("settled", SETTLED)):
    for want in ("REAL", "MIXED", "ARTIFACT"):
        cells = [k for k in runs if k[1] in G and lab(*ext[k][:2]) == want]
        if not cells:
            continue
        ratio = [float(x.group(3)) / s for k in cells for (_, s), x in zip(INIT, runs[k])]
        shrank = sum(r < 1 for r in ratio)
        cell_med = [st.median(float(x.group(3)) / s for (_, s), x in zip(INIT, runs[k])) for k in cells]
        print("%-9s %-8s cells %2d: final/initial spread median %.2f; runs that contracted %d/%d; "
              "cells with median ratio <1: %d/%d" % (grp, want, len(cells), st.median(ratio), shrank,
                                                      len(ratio), sum(c < 1 for c in cell_med), len(cells)))
