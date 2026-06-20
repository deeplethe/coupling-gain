"""Error bars for induced polarization: community-gap reduction ratio, default vs
confirmation-bias, K random seeds. Durable (jot) + short.
Usage: python induced_reps.py <model> [K] [N] [rounds]
"""
import sys
import random

import network as net
from society import run_llm_society, community_gap
from induced_polarization import CONFIRM_SYS, PROP
from jot import jot

LOG = "induced_reps"


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    jot(LOG, "== induced reps == %s K=%d N=%d rounds=%d" % (model, K, N, R))
    for label, sp in [("DEFAULT", None), ("CONFIRM", CONFIRM_SYS)]:
        ratios = []
        for k in range(K):
            A, comm = net.sbm_two(N, 0.85, 0.12, seed=3 + k)
            rng = random.Random(7 + k)
            x0 = [max(0.0, min(100.0, rng.gauss(25, 6) if comm[i] == 0 else rng.gauss(75, 6))) for i in range(N)]
            ig = community_gap(x0, comm)
            f = run_llm_society(model, A, x0, PROP, rounds=R, sys_prompt=sp, verbose=False)[-1]
            fg = community_gap(f, comm)
            ratio = fg / ig if ig else float("nan")
            ratios.append(ratio)
            jot(LOG, "  %s %s rep%d: gap %.0f->%.0f ratio=%.2f" % (model, label, k + 1, ig, fg, ratio))
        m, s = ms(ratios)
        jot(LOG, ">> %s %s: ratio=%.2f +/- %.2f  (K=%d)" % (model, label, m, s, K))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
