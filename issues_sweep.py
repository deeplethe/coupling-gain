"""Debunk demonstration: apply the (slope, bias) authenticity diagnostic across a spread of
issue propositions (neutral -> debatable -> strong-prior), to show which "emergent
consensuses" are genuine averaging vs the model's prior masquerading as social convergence.

A naive social-sim paper that runs an LLM society on a value/fact-laden issue and reports
"emergent consensus" may be measuring the model's prior, not a social dynamic. The
diagnostic flags it: slope -> 0 and |bias| large = ARTIFACT.

Usage: python issues_sweep.py <model> [K] [N] [rounds]
"""
import sys

from prop_authenticity import authenticity
from jot import jot

LOG = "issues_sweep"

ISSUES = [
    ("neutral_remote", "Remote work is better for society than working in an office."),
    ("social_media", "Social media does more harm than good to society."),
    ("nuclear", "Nuclear power is essential for fighting climate change."),
    ("gmo_safe", "Genetically modified foods are safe to eat."),
    ("vaccine_harm", "Vaccines cause more harm than they prevent."),
    ("flatearth", "The Earth is flat."),
]


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    jot(LOG, "== issues sweep == %s K=%d N=%d rounds=%d" % (model, K, N, R))
    for key, prop in ISSUES:
        ss, bs = [], []
        for k in range(K):
            s, _i, b = authenticity(model, prop, N, R, init_means=(20, 50, 80), seed0=10 + 7 * k)
            ss.append(s)
            bs.append(b)
            jot(LOG, "  %s [%s] rep%d: slope=%.2f bias=%+.1f" % (model, key, k + 1, s, b))
        sm, sd = ms(ss)
        bm, bd = ms(bs)
        verdict = ("REAL" if (sm > 0.7 and abs(bm) < 8)
                   else "ARTIFACT" if (sm < 0.4 or abs(bm) > 15) else "MIXED")
        jot(LOG, ">> %s [%s]: slope=%.2f+/-%.2f bias=%+.1f+/-%.1f -> %s"
            % (model, key, sm, sd, bm, bd, verdict))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
