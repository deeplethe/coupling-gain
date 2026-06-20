"""Interior-prior measurement WITH per-cell CIs + explicit thresholds.
Per rep k: run a society from each init (15/45/75) once, regress final-on-init -> slope_k.
Over K reps: report slope mean±std and final mean±std. Explicit verdict thresholds:
  CLEAN-ATTRACTOR: slope 95%-CI upper < 0.2 AND final within 12 of interior p
  ATTRACTOR: slope_mean < 0.35 ; AVERAGING: slope_mean > 0.65 ; else PARTIAL.
Usage: python interior_measure_ci.py <model> [K] [N] [rounds]
"""
import re
import sys
import math
import random

import network as net
from or_client import chat
from society import run_llm_society
from jot import jot

LOG = "interior_measure_ci"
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


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, ((sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)


def main():
    model = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    jot(LOG, "== interior measure CI == %s K=%d N=%d rounds=%d "
             "[CLEAN: slopeCI95_hi<0.2 & |final-p|<12 ; ATTRACTOR<0.35 ; AVERAGING>0.65 ; else PARTIAL]"
        % (model, K, N, R))
    for key, claim in CLAIMS:
        p = solo(model, claim)
        slopes, fmeans = [], []
        for k in range(K):
            xs, ys = [], []
            for init in INITS:
                im, fm = soc(model, claim, init, N, R, seed=int(init) * 13 + k * 101)
                xs.append(im)
                ys.append(fm)
            slopes.append(_lin(xs, ys))
            fmeans.append(sum(ys) / len(ys))
        sm, ssd = ms(slopes)
        fm, fsd = ms(fmeans)
        sse = ssd / math.sqrt(K)
        clean = (sm + 1.96 * sse < 0.2) and abs(fm - p) < 12 and 5 < p < 95
        verdict = ("CLEAN-ATTRACTOR" if clean
                   else "ATTRACTOR" if sm < 0.35 else "AVERAGING" if sm > 0.65 else "PARTIAL")
        jot(LOG, ">> %s [%s]: p=%.0f slope=%.2f±%.2f (CI95 hi %.2f) final=%.0f±%.0f -> %s"
            % (model, key, p, sm, ssd, sm + 1.96 * sse, fm, fsd, verdict))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
