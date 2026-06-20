"""Pairwise gamma for ONE model (parallelizable) -- to give the 8 open models that have p_ft but
not yet gamma, so the gamma<->p_ft anti-correlation (Prop.4) can be tested at n=16 with power.

Usage: python open_gamma_one.py <model> [reps] [inner]
"""
import sys

from gamma_probe import measure_gamma
from jot import jot

LOG = "open_gamma2"


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    inner = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    gs = []
    for r in range(reps):
        res = measure_gamma(model, reps=inner, verbose=False)
        g = res["gamma"]
        if g == g:  # not nan
            gs.append(g)
            jot(LOG, "  %-40s rep%d: gamma=%.3f (R2=%.2f)" % (model, r + 1, g, res["r2"]))
    if gs:
        m = sum(gs) / len(gs)
        sd = (sum((x - m) ** 2 for x in gs) / len(gs)) ** 0.5
        jot(LOG, ">> %-40s gamma = %.3f +/- %.3f (n=%d)" % (model, m, sd, len(gs)))


if __name__ == "__main__":
    main()
