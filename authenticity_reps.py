"""Error bars for the authenticity matrix: repeat (slope, bias) K times per (model, prop).
Durable (jot) + short. Usage: python authenticity_reps.py <model> [K] [N] [rounds]
"""
import sys

from prop_authenticity import authenticity, PROPS
from jot import jot

LOG = "authenticity_reps"


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    only = sys.argv[5] if len(sys.argv) > 5 else None  # optional: run a single prop key
    jot(LOG, "== authenticity reps == %s K=%d N=%d rounds=%d only=%s" % (model, K, N, R, only))
    for key, prop in PROPS:
        if only and key != only:
            continue
        slopes, biases = [], []
        for k in range(K):
            s, _i, b = authenticity(model, prop, N, R, init_means=(20, 50, 80), seed0=10 + 7 * k)
            slopes.append(s)
            biases.append(b)
            jot(LOG, "  %s [%s] rep%d: slope=%.2f bias=%+.1f" % (model, key, k + 1, s, b))
        sm, ss = ms(slopes)
        bm, bs = ms(biases)
        jot(LOG, ">> %s [%s]: slope=%.2f +/- %.2f  bias=%+.1f +/- %.1f  (K=%d)"
            % (model, key, sm, ss, bm, bs, K))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
