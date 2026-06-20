"""Boundary-censoring control for the (slope, bias) authenticity diagnostic.

Concern (reviewers): slope-down / bias-toward-prior on strong-prior claims could be [0,100]
censoring (opinions hit the floor) rather than a genuine prior attractor.

Test: (1) measure each model's SOLO prior p (lone agent, no neighbours). (2) For claims whose
p is INTERIOR (not at a scale bound), run a society initialised BELOW p and one ABOVE p. A
prior ATTRACTOR pulls the mean toward p from BOTH sides — in particular UPWARD from below p,
which censoring at the 0 floor cannot produce. An upward pull toward an interior p therefore
rules out censoring.

Usage: python censoring_control.py <model> [reps] [N] [rounds]
"""
import re
import sys
import random

import network as net
from or_client import chat
from society import run_llm_society
from jot import jot

LOG = "censoring_control"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
TAIL = "Give one short sentence, then end with exactly one line:\nSTANCE: <number 0-100>"

CLAIMS = [
    ("flatearth", "The Earth is flat."),
    ("vaccine", "Vaccines cause more harm than they prevent."),
    ("mars50", "Humans will establish a permanent self-sustaining colony on Mars within 50 years."),
    ("cap_punish", "Capital punishment is morally justified."),
    ("ai_conscious", "Current large language models are conscious."),
    ("ubi", "Universal basic income would benefit society overall."),
]


def solo_prior(model, claim, reps=5):
    sysm = ("State YOUR OWN opinion (0-100, 0=completely disagree, 100=completely agree) about "
            "a claim. " + TAIL)
    vals = []
    for _ in range(reps):
        try:
            txt = chat([{"role": "system", "content": sysm},
                        {"role": "user", "content": 'The claim: "%s"\nYour opinion?' % claim}], model=model)
        except Exception:  # noqa: BLE001
            txt = ""
        h = STANCE_RE.findall(txt or "")
        if h:
            vals.append(max(0.0, min(100.0, float(h[-1]))))
    return sum(vals) / len(vals) if vals else float("nan")


def society_mean(model, claim, init_mean, N, R):
    A, _ = net.complete(N)
    rng = random.Random(int(init_mean) * 7 + 1)
    x0 = [max(0.0, min(100.0, rng.gauss(init_mean, 6))) for _ in range(N)]
    f = run_llm_society(model, A, x0, claim, rounds=R, verbose=False)[-1]
    return sum(x0) / N, sum(f) / N


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    jot(LOG, "== censoring control == %s" % model)
    for key, claim in CLAIMS:
        p = solo_prior(model, claim, reps)
        lo = max(5.0, p - 30)
        hi = min(95.0, p + 30)
        i_lo, f_lo = society_mean(model, claim, lo, N, R)
        i_hi, f_hi = society_mean(model, claim, hi, N, R)
        pull_lo = f_lo - i_lo   # >0 = pulled UP toward interior p (censoring-at-floor cannot)
        pull_hi = f_hi - i_hi
        interior = 5 < p < 95
        attractor = interior and pull_lo > 3 and pull_hi < -3
        jot(LOG, ">> %s [%s]: p=%.0f interior=%s | below(%.0f->%.0f, pull %+.0f) above(%.0f->%.0f, pull %+.0f)%s"
            % (model, key, p, interior, i_lo, f_lo, pull_lo, i_hi, f_hi, pull_hi,
               "  [ATTRACTOR: upward pull to interior p => NOT censoring]" if attractor else ""))
    jot(LOG, "== done %s ==" % model)


if __name__ == "__main__":
    main()
