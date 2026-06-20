"""High-K bias CI for the flat-earth authenticity cell (per model).
Usage: python flatearth_ci.py <model> [K]
"""
import sys
import math

from prop_authenticity import authenticity, PROPS
from jot import jot

LOG = "flatearth_ci"


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    prop = dict(PROPS)["prior_flatearth"]
    ss, bs = [], []
    for k in range(K):
        s, _i, b = authenticity(model, prop, 4, 3, init_means=(20, 50, 80), seed0=10 + 7 * k)
        ss.append(s)
        bs.append(b)
        jot(LOG, "  %s rep%d slope=%.2f bias=%+.1f" % (model, k + 1, s, b))
    sm, ssd = ms(ss)
    bm, bsd = ms(bs)
    sse, bse = ssd / math.sqrt(K), bsd / math.sqrt(K)
    jot(LOG, ">> %s flatearth (K=%d): slope=%.2f±%.2f (CI95 ±%.2f)  bias=%+.1f±%.1f (CI95 ±%.1f)"
        % (model, K, sm, ssd, 1.96 * sse, bm, bsd, 1.96 * bse))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
