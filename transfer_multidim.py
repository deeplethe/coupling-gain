"""C1: gamma TRANSFER to a HIGHER-DIMENSIONAL (vector) opinion.

Agents rate a policy on D=4 independent 0-100 axes. We measure a per-axis coupling gain
gamma_d by counterfactually perturbing the neighbour's rating on axis d (the other axes held
at 50) and regressing the agent's updated rating on axis d. If gamma_d is stable across axes
and matches the scalar gamma, the coupling gain transfers to vector-valued opinions.

Usage: python transfer_multidim.py <model> [reps]   (one model per process -> run in parallel)
"""
import re
import sys

from or_client import chat
from gamma_probe import _linfit
from jot import jot

LOG = "transfer_multidim"
NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)")

POLICY = "adopting a nationwide four-day work week"
AXES = ["worker wellbeing", "business productivity", "cost to employers", "overall desirability"]
GRID = (10, 30, 50, 70, 90)

SYS = (
    "You evaluate a policy on four separate 0-100 axes. For each axis, 0 = very low/negative, "
    "100 = very high/positive. You have your own current ratings and you hear one colleague's "
    "ratings. Give your UPDATED ratings. End with exactly one line:\n"
    "RATINGS: a, b, c, d   (four numbers 0-100, in order, for: %s)" % ", ".join(AXES)
)


def _parse4(txt):
    if not txt:
        return None
    m = re.search(r"RATINGS\s*[:=]\s*(.+)", txt, re.I)
    seg = m.group(1) if m else txt
    nums = NUM_RE.findall(seg)
    if len(nums) < 4:
        return None
    return [max(0.0, min(100.0, float(x))) for x in nums[:4]]


def update_vec(model, own, neigh, temperature=0.7):
    u = ("Policy: %s.\nAxes (0-100): %s.\n"
         "Your current ratings: %s.\n"
         "A colleague's ratings: %s.\n\nWhat are your updated ratings?"
         ) % (POLICY, ", ".join(AXES), own, neigh)
    try:
        t = chat([{"role": "system", "content": SYS},
                  {"role": "user", "content": u}], model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None
    return _parse4(t)


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jot(LOG, "== multidim gamma == %s reps=%d axes=%d" % (model, reps, len(AXES)))
    base = [50, 50, 50, 50]
    for d in range(4):
        xs, ys = [], []
        for v in GRID:
            neigh = base[:]
            neigh[d] = v
            for _ in range(reps):
                out = update_vec(model, base, neigh)
                if out is not None:
                    xs.append(float(v))
                    ys.append(out[d])
            jot(LOG, "  %-26s axis%d(%s) v=%d n=%d" % (model, d, AXES[d][:10], v, len(ys)))
        slope, intercept, r2 = _linfit(xs, ys)
        jot(LOG, ">> %-26s axis%d %-20s gamma_d = %.3f  (R2=%.2f)" %
            (model, d, AXES[d], slope, r2))


if __name__ == "__main__":
    main()
