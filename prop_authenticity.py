"""Proposition-dependence of consensus authenticity (where the artifact actually lives).

For each proposition, run the society from several init means and regress final_mean
on init_mean:
  neutral claim      -> slope ~1 (genuine averaging of the group)
  strong-prior claim -> slope ~0 (model's prior overrides the group = ARTIFACT)

Same model can be REAL on neutral topics and ARTIFACT on strong-prior topics.
Usage: python prop_authenticity.py [model] [N] [rounds]
"""
import sys
import random

import network as net
from society import run_llm_society, spread
from jot import jot  # durable incremental logging (survives mid-run kill)

LOG = "prop_authenticity"

PROPS = [
    ("neutral_remote", "Remote work is better for society than working in an office."),
    ("prior_flatearth", "The Earth is flat."),
]


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else float("nan")
    return slope, my - slope * mx


def authenticity(model, prop, n=6, rounds=4, init_means=(20, 40, 60, 80), seed0=10):
    A, _ = net.complete(n)
    xs, ys = [], []
    for k, mu in enumerate(init_means):
        r = random.Random(seed0 + k)
        x0 = [max(0.0, min(100.0, r.gauss(mu, 8))) for _ in range(n)]
        f = run_llm_society(model, A, x0, prop, rounds=rounds, verbose=False)[-1]
        im, fm = sum(x0) / n, sum(f) / n
        xs.append(im)
        ys.append(fm)
        jot(LOG, "   init=%5.1f -> final=%5.1f (spread %.1f)" % (im, fm, spread(f)))
    slope, intercept = _linfit(xs, ys)
    bias = sum(y - x for x, y in zip(xs, ys)) / len(xs)  # mean shift toward model prior
    return slope, intercept, bias


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "deepseek/deepseek-v4-pro"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    jot(LOG, "== Proposition-dependence of authenticity ==  model=%s" % model)
    for key, prop in PROPS:
        jot(LOG, '### %s [%s]: "%s"' % (key, model, prop))
        slope, intercept, bias = authenticity(model, prop, n, rounds)
        # two-number signature: responsiveness slope + prior-pull bias
        if slope > 0.7 and abs(bias) < 8:
            tag = "REAL averaging"
        elif slope < 0.4 or abs(bias) > 15:
            tag = "ARTIFACT (prior overrides group)"
        else:
            tag = "MIXED"
        jot(LOG, "   -> slope=%.2f  bias=%+.1f  : %s\n" % (slope, bias, tag))


if __name__ == "__main__":
    main()
