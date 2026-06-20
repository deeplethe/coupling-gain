"""Debunk battery WITH CIs (the accept-blocking fix per reviewers): all 6 issues, K reps,
slope & bias mean +/- std + 95% CI on bias, per model. Feeds an error-bar'd Fig 3 + Table 1.
Usage: python issues_ci.py <model> [K] [N] [rounds]
"""
import sys
import math

from prop_authenticity import authenticity
from issues_sweep import ISSUES
from jot import jot

LOG = "issues_ci"


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    jot(LOG, "== issues CI == %s K=%d N=%d rounds=%d" % (model, K, N, R))
    for key, prop in ISSUES:
        ss, bs = [], []
        for k in range(K):
            s, _i, b = authenticity(model, prop, N, R, init_means=(20, 50, 80), seed0=10 + 7 * k)
            ss.append(s)
            bs.append(b)
        sm, ssd = ms(ss)
        bm, bsd = ms(bs)
        bse = bsd / math.sqrt(K)
        verdict = ("REAL" if (sm > 0.7 and abs(bm) < 8)
                   else "ARTIFACT" if (sm < 0.4 or abs(bm) > 15) else "MIXED")
        jot(LOG, ">> %s [%s]: slope=%.2f+/-%.2f bias=%+.1f+/-%.1f (CI95 bias +/-%.1f) -> %s"
            % (model, key, sm, ssd, bm, bsd, 1.96 * bse, verdict))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
