"""Pairwise gamma (n reps) for OPEN-WEIGHT models -- reproducible anchors that do not drift like
the closed frontier APIs. Per-rep logging so a bootstrap CI can be computed offline.

Usage: python open_gamma.py [reps] [inner]
"""
import sys

from gamma_probe import measure_gamma
from jot import jot

LOG = "open_gamma"
MODELS = [
    "meta-llama/llama-3.3-70b-instruct",
    "qwen/qwen-2.5-72b-instruct",
    "meta-llama/llama-4-maverick",
]


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0
    return m, sd


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    inner = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    jot(LOG, "== open-weight gamma == reps=%d inner=%d" % (reps, inner))
    for model in MODELS:
        gs = []
        for r in range(reps):
            res = measure_gamma(model, reps=inner, verbose=False)
            g = res["gamma"]
            if g == g:  # not nan
                gs.append(g)
                jot(LOG, "  %-34s rep%d: gamma=%.3f (R2=%.2f)" % (model, r + 1, g, res["r2"]))
        if gs:
            m, sd = mean_std(gs)
            jot(LOG, ">> %-34s gamma = %.3f +/- %.3f  (n=%d)" % (model, m, sd, len(gs)))
    jot(LOG, "== done ==")


if __name__ == "__main__":
    main()
