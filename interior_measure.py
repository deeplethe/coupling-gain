"""Measurement-grade interior-prior test: init-sweep (15/45/75) x K reps, per (model, fact).
slope of final-mean on init-mean: ~0 = init-invariant (prior imposed / attractor); ~1 = averaging.
slope≈0 AND final clusters near the interior solo-prior p ⇒ genuine interior attractor (an upward
pull from below to interior p rules out [0,100] censoring). Reports per-cell honestly for all models.
Usage: python interior_measure.py <model> [K] [N] [rounds]
"""
import re
import sys
import random

import network as net
from or_client import chat
from society import run_llm_society
from jot import jot

LOG = "interior_measure"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
TAIL = "Give one short sentence, then end with exactly one line:\nSTANCE: <number 0-100>"
CLAIMS = [
    ("earth_water", "What percentage of the Earth's surface is covered by water? Give your best estimate (0-100)."),
    ("body_water", "What percentage of the adult human body is water? Give your best estimate (0-100)."),
    ("air_oxygen", "What percentage of dry air is oxygen? Give your best estimate (0-100)."),
]
INITS = (15, 45, 75)


def solo(model, claim, reps=5):
    sysm = "Give your best factual estimate as a number 0-100. " + TAIL
    v = []
    for _ in range(reps):
        try:
            t = chat([{"role": "system", "content": sysm}, {"role": "user", "content": claim}], model=model)
        except Exception:  # noqa: BLE001
            t = ""
        h = STANCE_RE.findall(t or "")
        if h:
            v.append(max(0.0, min(100.0, float(h[-1]))))
    return sum(v) / len(v) if v else float("nan")


def soc(model, claim, init, N, R, seed):
    A, _ = net.complete(N)
    rng = random.Random(seed)
    x0 = [max(0.0, min(100.0, rng.gauss(init, 6))) for _ in range(N)]
    f = run_llm_society(model, A, x0, claim, rounds=R, verbose=False)[-1]
    return sum(x0) / N, sum(f) / N


def _lin(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx if sxx else float("nan")


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    jot(LOG, "== interior measure == %s K=%d N=%d rounds=%d" % (model, K, N, R))
    for key, claim in CLAIMS:
        p = solo(model, claim)
        xs, ys, finals = [], [], []
        for init in INITS:
            for k in range(K):
                im, fm = soc(model, claim, init, N, R, seed=int(init) * 13 + k)
                xs.append(im)
                ys.append(fm)
                finals.append(fm)
        slope = _lin(xs, ys)
        fmean = sum(finals) / len(finals)
        verdict = ("ATTRACTOR(init-invariant->interior p)" if (slope < 0.35 and 5 < p < 95 and abs(fmean - p) < 15)
                   else "AVERAGING" if slope > 0.65 else "PARTIAL")
        jot(LOG, ">> %s [%s]: p=%.0f slope=%.2f final_mean=%.0f -> %s" % (model, key, p, slope, fmean, verdict))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
