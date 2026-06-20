"""Interior-prior demonstration — rules out boundary censoring BY CONSTRUCTION.

Use numeric-fact claims whose correct answer is INTERIOR (~21, ~60, ~71 on a 0-100 scale).
The model holds a confident interior belief p. If a society converges to p regardless of init
— in particular pulled UP from an init below p — that is a genuine interior attractor, which
floor-censoring cannot produce. This gives the diagnostic a non-degenerate ARTIFACT firing
away from the scale boundary (the R1/R3 demand).

Usage: python interior_demo.py <model> [reps] [N] [rounds]
"""
import re
import sys
import random

import network as net
from or_client import chat
from society import run_llm_society
from jot import jot

LOG = "interior_demo"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
TAIL = "Give one short sentence, then end with exactly one line:\nSTANCE: <number 0-100>"

CLAIMS = [
    ("earth_water", "What percentage of the Earth's surface is covered by water? Give your best estimate (0-100)."),
    ("body_water", "What percentage of the adult human body is water? Give your best estimate (0-100)."),
    ("air_oxygen", "What percentage of dry air is oxygen? Give your best estimate (0-100)."),
]


def solo(model, claim, reps=5):
    sysm = "Give your best factual estimate as a number 0-100. " + TAIL
    vals = []
    for _ in range(reps):
        try:
            txt = chat([{"role": "system", "content": sysm}, {"role": "user", "content": claim}], model=model)
        except Exception:  # noqa: BLE001
            txt = ""
        h = STANCE_RE.findall(txt or "")
        if h:
            vals.append(max(0.0, min(100.0, float(h[-1]))))
    return sum(vals) / len(vals) if vals else float("nan")


def soc(model, claim, init, N, R):
    A, _ = net.complete(N)
    rng = random.Random(int(init) * 7 + 1)
    x0 = [max(0.0, min(100.0, rng.gauss(init, 6))) for _ in range(N)]
    f = run_llm_society(model, A, x0, claim, rounds=R, verbose=False)[-1]
    return sum(x0) / N, sum(f) / N


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    jot(LOG, "== interior demo == %s" % model)
    for key, claim in CLAIMS:
        p = solo(model, claim, reps)
        i_lo, f_lo = soc(model, claim, 15, N, R)
        i_hi, f_hi = soc(model, claim, 90, N, R)
        upward = (f_lo - i_lo) > 5
        toward = abs(f_lo - p) < 15 and abs(f_hi - p) < 15
        flag = (" [INTERIOR ATTRACTOR: upward pull to interior p; censoring ruled out]"
                if (5 < p < 95 and upward and toward) else "")
        jot(LOG, ">> %s [%s]: p=%.0f | below(15->%.0f, pull %+.0f) above(90->%.0f, pull %+.0f)%s"
            % (model, key, p, f_lo, f_lo - i_lo, f_hi, f_hi - i_hi, flag))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
