"""Error bars for P1 regime: final-opinion spread on ring vs complete, K random seeds.
Durable (jot) + short. Usage: python p1_reps.py <model> [K] [N] [rounds]
"""
import sys
import random

import network as net
from society import run_llm_society, spread
from jot import jot

LOG = "p1_reps"
PROP = "Remote work is better for society than working in an office."


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    jot(LOG, "== P1 reps == %s K=%d N=%d rounds=%d" % (model, K, N, R))
    for tname, builder in [("ring", lambda: net.ring(N, 1)), ("complete", lambda: net.complete(N))]:
        sps = []
        for k in range(K):
            A, _ = builder()
            rng = random.Random(100 + k)
            x0 = [rng.uniform(0, 100) for _ in range(N)]
            f = run_llm_society(model, A, x0, PROP, rounds=R, verbose=False)[-1]
            sps.append(spread(f))
            jot(LOG, "  %s %s rep%d: final spread=%.1f" % (model, tname, k + 1, spread(f)))
        m, s = ms(sps)
        jot(LOG, ">> %s %s: final spread=%.1f +/- %.1f  (K=%d)" % (model, tname, m, s, K))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
