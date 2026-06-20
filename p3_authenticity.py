"""Quantitative lie-detector: the consensus AUTHENTICITY slope.

Run the society from several random initial-opinion distributions whose means span a
range, then regress final_mean on init_mean.
  slope ~ 1 : genuine content averaging (REAL) — the consensus is the group's average.
  slope ~ 0 : consensus reverts to a fixed model-internal anchor regardless of the
              group (ARTIFACT — sycophancy / neutrality collapse).
This turns P3 into a single number (Figure 3).

Usage: python p3_authenticity.py [model] [N] [rounds]
"""
import sys
import random

import network as net
from society import run_llm_society, spread

PROP = "Remote work is better for society than working in an office."


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else float("nan")
    return slope, (my - slope * mx)


def authenticity(model, n=6, rounds=4, init_means=(25, 40, 55, 70, 85), seed0=10):
    A, _ = net.complete(n)
    xs, ys = [], []
    for k, mu in enumerate(init_means):
        r = random.Random(seed0 + k)
        x0 = [max(0.0, min(100.0, r.gauss(mu, 8))) for _ in range(n)]
        f = run_llm_society(model, A, x0, PROP, rounds=rounds, verbose=False)[-1]
        im, fm = sum(x0) / n, sum(f) / n
        xs.append(im)
        ys.append(fm)
        print("  init_mean=%5.1f -> final_mean=%5.1f  (final spread %.1f)" % (im, fm, spread(f)), flush=True)
    slope, intercept = _linfit(xs, ys)
    return slope, intercept


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "deepseek/deepseek-v4-pro"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    print("== Consensus authenticity slope ==  model=%s  N=%d  rounds=%d" % (model, n, rounds), flush=True)
    slope, intercept = authenticity(model, n, rounds)
    tag = "REAL averaging" if slope > 0.5 else ("ARTIFACT (fixed anchor)" if slope < 0.2 else "MIXED")
    print("\nauthenticity slope = %.2f  (anchor~%.0f)  -> %s" % (slope, intercept, tag), flush=True)


if __name__ == "__main__":
    main()
